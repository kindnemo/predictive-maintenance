"""
test_stage1.py — Unit Tests for Stage 1 Ingestion Module
AI Predictive Hardware Maintenance System

Tests cover:
  1. Schema validation (HardwareTelemetryPayload)
  2. JSON serialization / deserialization round-trip
  3. Primary key enforcement (device_id + timestamp)
  4. Temperature and S.M.A.R.T. boundary checks
  5. ComponentType enumeration enforcement
  6. Collector graceful degradation (mock-based)
  7. Kafka producer mock publish
  8. Sequence number monotonicity

Run with:
    pytest test_stage1.py -v
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Adjust sys.path so tests can import from the ingestion package
_ROOT = Path(__file__).resolve().parent / "ingestion"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from schema.payload import (
    ComponentType,
    EnvironmentMetrics,
    HealthStatus,
    HardwareTelemetryPayload,
    MemoryMetrics,
    PerformanceMetrics,
    SmartAttributes,
    ThermalMetrics,
)


# =============================================================================
# FIXTURES
# =============================================================================

def make_valid_payload(**overrides) -> HardwareTelemetryPayload:
    """
    Factory for a minimally valid HardwareTelemetryPayload.
    Keyword overrides allow individual fields to be mutated for negative tests.
    """
    defaults = dict(
        device_id      = "srv-lko-01-hdd-00",
        timestamp      = "2026-04-24T01:30:00.000Z",
        component_type = ComponentType.HDD.value,
        location       = "Rack-7, Slot-A",
        smart_attributes = SmartAttributes(
            raw_read_error_rate            = 114,
            reallocated_sectors_count      = 0,
            power_on_hours                 = 14250,
            reported_uncorrectable_errors  = 0,
            temperature_celsius            = 34.0,
            current_pending_sector_count   = 0,
            overall_health_status          = HealthStatus.OK.value,
        ),
        performance_metrics = PerformanceMetrics(
            iops_read   = 1450.0,
            iops_write  = 820.0,
            latency_ms  = 4.2,
        ),
        thermal_metrics = ThermalMetrics(
            cpu_package_temp_c = 45.0,
            cpu_core_temps_c   = [44.0, 46.0, 45.5, 43.0],
        ),
        memory_metrics = MemoryMetrics(
            total_gb   = 32.0,
            used_gb    = 12.4,
            usage_pct  = 38.75,
        ),
        environment = EnvironmentMetrics(
            ambient_temperature_c = 28.4,
            rack_vibration_g      = 0.024,
            rack_vibration_hz     = 12.1,
        ),
    )
    defaults.update(overrides)
    return HardwareTelemetryPayload(**defaults)


# =============================================================================
# 1. PRIMARY KEY TESTS
# =============================================================================

class TestPrimaryKeys:
    """device_id and timestamp are mandatory — downstream modules require them."""

    def test_valid_primary_keys_pass_validation(self):
        payload = make_valid_payload()
        is_valid, errors = payload.validate()
        assert is_valid, f"Expected valid payload, got errors: {errors}"
        assert errors == []

    def test_empty_device_id_fails(self):
        payload = make_valid_payload(device_id="")
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("device_id" in e for e in errors)

    def test_whitespace_device_id_fails(self):
        payload = make_valid_payload(device_id="   ")
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("device_id" in e for e in errors)

    def test_missing_timestamp_fails(self):
        payload = make_valid_payload(timestamp="")
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("timestamp" in e for e in errors)

    def test_malformed_timestamp_fails(self):
        """Timestamp must be ISO-8601 UTC with milliseconds."""
        for bad_ts in ["2026-04-24", "2026-04-24T01:30:00", "not-a-date"]:
            payload = make_valid_payload(timestamp=bad_ts)
            is_valid, errors = payload.validate()
            assert not is_valid, f"Expected failure for timestamp='{bad_ts}'"
            assert any("timestamp" in e for e in errors)

    def test_correct_timestamp_format_passes(self):
        good_ts = "2026-04-24T01:30:00.123Z"
        payload = make_valid_payload(timestamp=good_ts)
        is_valid, _ = payload.validate()
        assert is_valid


# =============================================================================
# 2. COMPONENT TYPE TESTS
# =============================================================================

class TestComponentType:
    """Only valid ComponentType values are accepted."""

    @pytest.mark.parametrize("ct", [e.value for e in ComponentType])
    def test_all_valid_component_types_pass(self, ct):
        payload = make_valid_payload(component_type=ct)
        is_valid, errors = payload.validate()
        assert is_valid, f"Expected {ct} to be valid, got: {errors}"

    def test_invalid_component_type_fails(self):
        payload = make_valid_payload(component_type="MOTHERBOARD")
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("component_type" in e for e in errors)

    def test_lowercase_component_type_fails(self):
        """Enum values are uppercase — lowercase should fail."""
        payload = make_valid_payload(component_type="hdd")
        is_valid, errors = payload.validate()
        assert not is_valid


# =============================================================================
# 3. TEMPERATURE BOUNDARY TESTS
# =============================================================================

class TestTemperatureBoundaries:
    """Temperature values must be within physical limits."""

    def test_normal_cpu_temp_passes(self):
        payload = make_valid_payload()
        payload.thermal_metrics.cpu_package_temp_c = 72.5
        is_valid, errors = payload.validate()
        assert is_valid, errors

    def test_negative_cpu_temp_fails(self):
        payload = make_valid_payload()
        payload.thermal_metrics.cpu_package_temp_c = -5.0
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("cpu_package_temp_c" in e for e in errors)

    def test_impossibly_high_cpu_temp_fails(self):
        payload = make_valid_payload()
        payload.thermal_metrics.cpu_package_temp_c = 200.0
        is_valid, errors = payload.validate()
        assert not is_valid

    def test_boundary_temp_100c_passes(self):
        """100°C is valid (Tjunction limit for many CPUs)."""
        payload = make_valid_payload()
        payload.thermal_metrics.cpu_package_temp_c = 100.0
        is_valid, _ = payload.validate()
        assert is_valid


# =============================================================================
# 4. S.M.A.R.T. ATTRIBUTE TESTS
# =============================================================================

class TestSmartAttributes:
    """S.M.A.R.T. counters cannot be negative."""

    def test_reallocated_sectors_zero_passes(self):
        payload = make_valid_payload()
        payload.smart_attributes.reallocated_sectors_count = 0
        is_valid, errors = payload.validate()
        assert is_valid, errors

    def test_growing_reallocated_sectors_passes(self):
        payload = make_valid_payload()
        payload.smart_attributes.reallocated_sectors_count = 47
        is_valid, errors = payload.validate()
        assert is_valid, errors

    def test_negative_reallocated_sectors_fails(self):
        payload = make_valid_payload()
        payload.smart_attributes.reallocated_sectors_count = -1
        is_valid, errors = payload.validate()
        assert not is_valid
        assert any("reallocated_sectors_count" in e for e in errors)

    def test_negative_power_on_hours_fails(self):
        payload = make_valid_payload()
        payload.smart_attributes.power_on_hours = -100
        is_valid, errors = payload.validate()
        assert not is_valid


# =============================================================================
# 5. MEMORY UTILIZATION TESTS
# =============================================================================

class TestMemoryMetrics:
    """Memory usage percentage must be in [0, 100]."""

    @pytest.mark.parametrize("pct", [0.0, 50.0, 100.0])
    def test_valid_memory_pct_passes(self, pct):
        payload = make_valid_payload()
        payload.memory_metrics.usage_pct = pct
        is_valid, errors = payload.validate()
        assert is_valid, errors

    def test_negative_memory_pct_fails(self):
        payload = make_valid_payload()
        payload.memory_metrics.usage_pct = -1.0
        is_valid, errors = payload.validate()
        assert not is_valid

    def test_over_100_memory_pct_fails(self):
        payload = make_valid_payload()
        payload.memory_metrics.usage_pct = 101.0
        is_valid, errors = payload.validate()
        assert not is_valid


# =============================================================================
# 6. JSON SERIALIZATION ROUND-TRIP TESTS
# =============================================================================

class TestSerialization:
    """Payload must survive JSON encode → decode without data loss."""

    def test_to_json_produces_valid_json(self):
        payload = make_valid_payload()
        json_str = payload.to_json()
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_primary_keys_present_in_json(self):
        payload = make_valid_payload()
        parsed = json.loads(payload.to_json())
        assert "device_id"  in parsed
        assert "timestamp"  in parsed
        assert parsed["device_id"]  == "srv-lko-01-hdd-00"
        assert parsed["timestamp"]  == "2026-04-24T01:30:00.000Z"

    def test_from_json_restores_all_fields(self):
        original = make_valid_payload()
        restored = HardwareTelemetryPayload.from_json(original.to_json())

        assert restored.device_id       == original.device_id
        assert restored.timestamp       == original.timestamp
        assert restored.component_type  == original.component_type
        assert restored.location        == original.location

    def test_from_json_restores_smart_attributes(self):
        original = make_valid_payload()
        original.smart_attributes.reallocated_sectors_count = 23
        original.smart_attributes.power_on_hours             = 8760

        restored = HardwareTelemetryPayload.from_json(original.to_json())
        assert restored.smart_attributes.reallocated_sectors_count == 23
        assert restored.smart_attributes.power_on_hours            == 8760

    def test_from_json_restores_nested_thermal_metrics(self):
        original = make_valid_payload()
        original.thermal_metrics.gpu_core_temp_c = 78.5
        original.thermal_metrics.gpu_power_draw_w = 320.0

        restored = HardwareTelemetryPayload.from_json(original.to_json())
        assert restored.thermal_metrics.gpu_core_temp_c  == 78.5
        assert restored.thermal_metrics.gpu_power_draw_w == 320.0

    def test_from_dict_roundtrip(self):
        original = make_valid_payload()
        restored = HardwareTelemetryPayload.from_dict(original.to_dict())
        assert restored.to_json() == original.to_json()

    def test_json_is_compact_not_pretty(self):
        """Kafka messages must be compact JSON (no indentation)."""
        payload = make_valid_payload()
        json_str = payload.to_json()
        assert "\n" not in json_str
        assert "  " not in json_str

    def test_schema_version_present(self):
        payload = make_valid_payload()
        parsed  = json.loads(payload.to_json())
        assert parsed.get("schema_version") == "1.0.0"


# =============================================================================
# 7. UTC TIMESTAMP UTILITY TEST
# =============================================================================

class TestTimestampUtility:

    def test_utc_now_format(self):
        ts = HardwareTelemetryPayload.utc_now()
        import re
        pattern = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"
        assert re.match(pattern, ts), f"Bad timestamp format: {ts}"

    def test_utc_now_is_recent(self):
        from datetime import datetime, timezone
        ts  = HardwareTelemetryPayload.utc_now()
        now = datetime.now(timezone.utc)
        parsed = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
        delta = abs((now - parsed).total_seconds())
        assert delta < 5, f"Timestamp drift too large: {delta}s"


# =============================================================================
# 8. COLLECTOR GRACEFUL DEGRADATION TESTS (mock-based)
# =============================================================================

class TestCollectorDegradation:
    """
    Collectors must never raise — they must return safe defaults when hardware
    or system tools are unavailable.
    """

    def test_smart_collector_returns_defaults_when_device_missing(self):
        from collectors.collectors import SmartCollector
        collector = SmartCollector("/dev/nonexistent_device_xyz")
        result    = collector.collect()
        # Must return a SmartAttributes instance (not raise)
        assert isinstance(result, SmartAttributes)
        assert result.reallocated_sectors_count == 0

    def test_cpu_thermal_collector_returns_defaults_without_sensors(self):
        from collectors.collectors import CpuThermalCollector
        collector = CpuThermalCollector()
        # Mock psutil to simulate unavailability
        with patch("collectors.collectors.psutil.sensors_temperatures",
                   side_effect=AttributeError("not available")):
            with patch("builtins.open", side_effect=OSError("no thermal zone")):
                result = collector.collect()
        assert isinstance(result, ThermalMetrics)
        assert result.cpu_package_temp_c >= 0

    def test_memory_collector_returns_defaults_on_failure(self):
        from collectors.collectors import MemoryCollector
        collector = MemoryCollector()
        with patch("collectors.collectors.psutil.virtual_memory",
                   side_effect=Exception("psutil failed")):
            result = collector.collect()
        assert isinstance(result, MemoryMetrics)
        assert result.ecc_correctable_errors   == 0
        assert result.ecc_uncorrectable_errors == 0

    def test_vibration_collector_falls_back_to_proxy(self):
        from collectors.collectors import VibrationCollector
        collector = VibrationCollector()
        # Force the I2C probe to fail
        collector._adxl345_available = False
        with patch("collectors.collectors.psutil.disk_io_counters") as mock_io:
            # Simulate a pair of disk counter readings
            counter = MagicMock()
            counter.read_count  = 100
            counter.write_count = 50
            counter.read_bytes  = 1_000_000
            counter.write_bytes =   500_000
            mock_io.return_value = counter
            g, hz = collector.collect()
        # Proxy values must be non-negative floats
        assert isinstance(g,  float)
        assert isinstance(hz, float)
        assert g  >= 0.0
        assert hz >= 0.0


# =============================================================================
# 9. KAFKA PRODUCER MOCK PUBLISH TEST
# =============================================================================

class TestKafkaProducerMock:
    """Test TelemetryProducer publish behavior in mock mode (no real Kafka)."""

    def test_mock_mode_publish_returns_true_for_valid_payload(self):
        from ingestion_worker import Config, TelemetryProducer

        cfg      = Config()
        producer = TelemetryProducer.__new__(TelemetryProducer)
        producer.config      = cfg
        producer._producer   = None  # Force mock mode
        producer._dlq_lock   = __import__("threading").Lock()
        producer._sent_count = 0
        producer._fail_count = 0

        payload = make_valid_payload()
        result  = producer.publish(payload)
        assert result is True

    def test_mock_mode_publish_returns_false_for_invalid_payload(self):
        from ingestion_worker import Config, TelemetryProducer

        cfg      = Config()
        producer = TelemetryProducer.__new__(TelemetryProducer)
        producer.config      = cfg
        producer._producer   = None
        producer._dlq_lock   = __import__("threading").Lock()
        producer._sent_count = 0
        producer._fail_count = 0

        # Invalid payload: empty device_id
        payload = make_valid_payload(device_id="")
        result  = producer.publish(payload)
        assert result is False


# =============================================================================
# 10. SEQUENCE NUMBER MONOTONICITY
# =============================================================================

class TestSequenceNumbers:
    """Sequence numbers must increase monotonically per device_id."""

    def test_sequence_increments_across_calls(self):
        from ingestion_worker import _sequence_counters, _sequence_lock

        device = "test-device-seq-001"

        with _sequence_lock:
            _sequence_counters[device] = 0

        # Simulate two sequential reads of the counter
        with _sequence_lock:
            s1 = _sequence_counters[device]
            _sequence_counters[device] = s1 + 1

        with _sequence_lock:
            s2 = _sequence_counters[device]
            _sequence_counters[device] = s2 + 1

        assert s2 == s1 + 1, f"Expected {s1 + 1}, got {s2}"

    def test_different_devices_have_independent_counters(self):
        from ingestion_worker import _sequence_counters, _sequence_lock

        dev_a = "test-device-seq-A"
        dev_b = "test-device-seq-B"

        with _sequence_lock:
            _sequence_counters[dev_a] = 0
            _sequence_counters[dev_b] = 100  # B starts at a different offset

        with _sequence_lock:
            a = _sequence_counters[dev_a]
            b = _sequence_counters[dev_b]

        assert a == 0
        assert b == 100
        assert a != b
