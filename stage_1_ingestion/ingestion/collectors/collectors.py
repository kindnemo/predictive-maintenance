"""
collectors.py — Hardware Telemetry Collectors
Stage 1 — Multi-Modal Telemetry Ingestion Module

Each collector is a self-contained class responsible for reading one category
of hardware telemetry. Every collector returns data that maps directly to the
corresponding section of HardwareTelemetryPayload (Appendix A schema).

Collectors are designed to:
  1. Be completely independent — no shared state between collectors
  2. Degrade gracefully — return safe defaults if hardware/tool is unavailable
  3. Log all errors without raising — the ingestion loop must never crash due
     to a single sensor reading failure

Hardware support:
  - S.M.A.R.T. : via pySMART / smartctl subprocess fallback
  - CPU temps   : via psutil + sensors subprocess fallback
  - GPU temps   : via pynvml (NVIDIA) with graceful fallback
  - RAM/ECC     : via psutil + dmidecode for ECC counters
  - Vibration   : via I2C ADXL345 accelerometer with I/O-based proxy fallback
  - Environment : via lm-sensors + psutil

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Optional

import psutil

# ``psutil.sensors_temperatures`` is not exposed by every platform build
# (notably Windows). Keep a callable stub so collectors and downstream tests
# can use the same graceful-fallback path everywhere.
if not hasattr(psutil, "sensors_temperatures"):
    psutil.sensors_temperatures = lambda: {}  # type: ignore[attr-defined]

from schema.payload import (
    ComponentType,
    EnvironmentMetrics,
    HealthStatus,
    MemoryMetrics,
    PerformanceMetrics,
    SmartAttributes,
    ThermalMetrics,
)

logger = logging.getLogger(__name__)


# =============================================================================
# HELPER UTILITIES
# =============================================================================

def _run_command(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    """
    Run a shell command safely and return (returncode, stdout, stderr).
    Never raises — always returns a tuple so callers can inspect the result.
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except FileNotFoundError:
        logger.warning("Command not found: %s", cmd[0])
        return -1, "", f"Command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        logger.warning("Command timed out after %ds: %s", timeout, " ".join(cmd))
        return -1, "", "TimeoutExpired"
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error running %s: %s", cmd, exc)
        return -1, "", str(exc)


# =============================================================================
# 1. S.M.A.R.T. COLLECTOR
# =============================================================================

class SmartCollector:
    """
    Collects S.M.A.R.T. attributes for a given block device using pySMART
    with a smartctl subprocess fallback.

    The seven attributes collected are the most predictive for RUL forecasting
    as identified in the literature review (Chapter 2).

    Usage:
        collector = SmartCollector("/dev/sda")
        attrs = collector.collect()
    """

    # Mapping of ATA attribute IDs to their SmartAttributes field names.
    # Only the attributes required by the Stage 2 feature engineering module
    # are listed here to keep payloads compact.
    ATTRIBUTE_MAP: dict[int, str] = {
        1:   "raw_read_error_rate",
        5:   "reallocated_sectors_count",
        9:   "power_on_hours",
        187: "reported_uncorrectable_errors",
        188: "command_timeout",
        194: "temperature_celsius",
        197: "current_pending_sector_count",
        198: "offline_uncorrectable_sectors",
        231: "ssd_life_left_pct",
        241: "total_lbas_written",
    }

    def __init__(self, device_path: str) -> None:
        """
        Args:
            device_path: Block device path, e.g. "/dev/sda" or "/dev/nvme0n1"
        """
        self.device_path = device_path

    def collect(self) -> SmartAttributes:
        """
        Read S.M.A.R.T. attributes from the device.

        Attempts pySMART first (rich Python API), falls back to parsing
        raw smartctl JSON output if pySMART is not installed.

        Returns:
            SmartAttributes: Populated dataclass, or safe defaults on failure.
        """
        # --- Attempt 1: pySMART (preferred) ---
        try:
            return self._collect_via_pysmartlib()
        except ImportError:
            logger.info("pySMART not installed — falling back to smartctl subprocess")
        except Exception as exc:  # noqa: BLE001
            logger.warning("pySMART collection failed: %s — trying subprocess", exc)

        # --- Attempt 2: smartctl JSON output ---
        try:
            return self._collect_via_smartctl_json()
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "All S.M.A.R.T. collection methods failed for %s: %s",
                self.device_path, exc
            )
            return SmartAttributes()

    def _collect_via_pysmartlib(self) -> SmartAttributes:
        """Use pySMART library for rich attribute parsing."""
        from pySMART import Device  # type: ignore[import]

        device = Device(self.device_path)

        # --- Overall health ---
        overall_health = HealthStatus.UNKNOWN.value
        if device.assessment == "PASS":
            overall_health = HealthStatus.OK.value
        elif device.assessment == "FAIL":
            overall_health = HealthStatus.FAILED.value

        attrs = SmartAttributes(overall_health_status=overall_health)

        if not device.attributes:
            logger.warning("No S.M.A.R.T. attributes returned for %s", self.device_path)
            return attrs

        # Populate attributes by iterating device.attributes list.
        # pySMART attributes are indexed by attribute ID (0-255).
        for attr_id, field_name in self.ATTRIBUTE_MAP.items():
            try:
                attr = device.attributes[attr_id]
                if attr is not None:
                    raw_value = int(attr.raw)
                    setattr(attrs, field_name, raw_value)
            except (IndexError, TypeError, ValueError):
                # Attribute not present on this drive model — leave default
                pass

        return attrs

    def _collect_via_smartctl_json(self) -> SmartAttributes:
        """
        Fall back to parsing `smartctl --json` output.
        Requires smartmontools >= 7.0 for --json support.
        """
        import json as _json

        rc, stdout, stderr = _run_command(
            ["smartctl", "--all", "--json", self.device_path],
            timeout=20,
        )

        # smartctl exit codes 0 and 4 are acceptable (4 = some attrs failed
        # threshold but drive is still readable — important to still capture)
        if rc not in (0, 4) or not stdout.strip():
            logger.warning(
                "smartctl exited %d for %s: %s", rc, self.device_path, stderr
            )
            return SmartAttributes()

        data = _json.loads(stdout)
        attrs = SmartAttributes()

        # Overall health test result
        if data.get("smart_status", {}).get("passed"):
            attrs.overall_health_status = HealthStatus.OK.value
        else:
            attrs.overall_health_status = HealthStatus.FAILED.value

        # Parse the ata_smart_attributes table
        for attr_entry in data.get("ata_smart_attributes", {}).get("table", []):
            attr_id    = attr_entry.get("id", -1)
            field_name = self.ATTRIBUTE_MAP.get(attr_id)
            if field_name:
                raw_str = attr_entry.get("raw", {}).get("string", "0")
                # Raw strings can be "14250" or "14250 (0 117 0)" — take first token
                try:
                    raw_val = int(raw_str.split()[0])
                    setattr(attrs, field_name, raw_val)
                except (ValueError, IndexError):
                    pass

        # NVMe drives expose temperature differently
        nvme_temp = data.get("temperature", {}).get("current")
        if nvme_temp is not None:
            attrs.temperature_celsius = float(nvme_temp)

        return attrs


# =============================================================================
# 2. CPU THERMAL COLLECTOR
# =============================================================================

class CpuThermalCollector:
    """
    Collects CPU temperature, per-core readings, utilization, and thermal
    throttling status.

    Primary source: psutil.sensors_temperatures()
    Fallback: /sys/class/thermal/thermal_zone*/temp on Linux
    """

    def collect(self) -> ThermalMetrics:
        """
        Read CPU thermal data and return a populated ThermalMetrics instance.

        Returns:
            ThermalMetrics: Populated with CPU fields; GPU fields remain None.
        """
        thermal = ThermalMetrics()

        try:
            thermal.cpu_package_temp_c = self._read_cpu_package_temp()
            thermal.cpu_core_temps_c   = self._read_cpu_core_temps()
            thermal.cpu_throttling_active = self._detect_throttling()
        except Exception as exc:  # noqa: BLE001
            logger.error("CPU thermal collection failed: %s", exc)

        return thermal

    def _read_cpu_package_temp(self) -> float:
        """
        Read the CPU package (die) temperature.
        Checks coretemp → k10temp → acpitz in priority order.
        """
        try:
            sensors = psutil.sensors_temperatures()
        except AttributeError:
            # sensors_temperatures() not available on this platform
            return self._read_thermal_zone_fallback()

        # Priority order of sensor names for package temperature
        priority_keys = ["coretemp", "k10temp", "zenpower", "acpitz"]
        for key in priority_keys:
            entries = sensors.get(key, [])
            for entry in entries:
                label = (entry.label or "").lower()
                # Package-level entry vs per-core entry
                if "package" in label or "tdie" in label or "tccd" in label:
                    return round(entry.current, 2)

        # Fallback: first available reading from any sensor
        for entries in sensors.values():
            if entries:
                return round(entries[0].current, 2)

        return self._read_thermal_zone_fallback()

    def _read_cpu_core_temps(self) -> list[float]:
        """
        Read per-core temperatures. Returns empty list if unavailable.
        Per-core data is used to detect hotspot cores — a sign of degradation.
        """
        try:
            sensors = psutil.sensors_temperatures()
        except AttributeError:
            return []

        core_temps: list[float] = []
        for key in ["coretemp", "k10temp", "zenpower"]:
            entries = sensors.get(key, [])
            for entry in entries:
                label = (entry.label or "").lower()
                if "core" in label:
                    core_temps.append(round(entry.current, 2))
            if core_temps:
                return core_temps

        return core_temps

    def _detect_throttling(self) -> bool:
        """
        Detect thermal throttling via MSR register or /sys/devices paths.
        A throttled CPU is a strong indicator of thermal runaway or cooling failure.

        Returns True if throttling is currently active.
        """
        # Check Linux thermal throttle counter in /proc/cpuinfo or sysfs
        throttle_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
        max_freq_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"

        try:
            if os.path.exists(throttle_path) and os.path.exists(max_freq_path):
                with open(throttle_path) as f:
                    cur_freq = int(f.read().strip())
                with open(max_freq_path) as f:
                    max_freq = int(f.read().strip())
                # If current frequency < 85% of max, consider throttling active
                return cur_freq < (max_freq * 0.85)
        except (OSError, ValueError):
            pass

        return False

    def _read_thermal_zone_fallback(self) -> float:
        """
        Read temperature from /sys/class/thermal/thermal_zone0/temp.
        This path exists on virtually all Linux systems including ARM/embedded.
        """
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                # Value is in millidegrees Celsius
                return round(int(f.read().strip()) / 1000.0, 2)
        except (OSError, ValueError):
            logger.warning("Could not read thermal zone — defaulting to 0.0°C")
            return 0.0


# =============================================================================
# 3. GPU THERMAL COLLECTOR
# =============================================================================

class GpuThermalCollector:
    """
    Collects NVIDIA GPU telemetry using pynvml.
    Handles systems with no GPU gracefully (all GPU fields remain None).

    For AMD GPU support, a ROCm-based collector would be added here in a
    future iteration (see Chapter 6 — Future Scope).
    """

    def __init__(self) -> None:
        self._nvml_initialized = False
        self._gpu_count = 0
        self._initialize_nvml()

    def _initialize_nvml(self) -> None:
        """Initialize the NVIDIA Management Library. Safe to call repeatedly."""
        try:
            import pynvml  # type: ignore[import]
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self._gpu_count = pynvml.nvmlDeviceGetCount()
            logger.info("NVML initialized. %d GPU(s) detected.", self._gpu_count)
        except ImportError:
            logger.info("pynvml not installed — GPU metrics will be None")
        except Exception as exc:  # noqa: BLE001
            logger.info("NVML init failed (no GPU?): %s", exc)

    def collect(self, gpu_index: int = 0) -> ThermalMetrics:
        """
        Collect GPU thermal metrics for the specified GPU.

        Args:
            gpu_index: Index of the GPU to query (0-based). Defaults to 0.

        Returns:
            ThermalMetrics: GPU fields populated; CPU fields remain at defaults.
        """
        thermal = ThermalMetrics()

        if not self._nvml_initialized or self._gpu_count == 0:
            return thermal

        if gpu_index >= self._gpu_count:
            logger.warning("GPU index %d not found (%d GPUs present)", gpu_index, self._gpu_count)
            return thermal

        try:
            import pynvml  # type: ignore[import]
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

            # Core temperature
            thermal.gpu_core_temp_c = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )

            # Power draw
            try:
                power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                thermal.gpu_power_draw_w = round(power_mw / 1000.0, 2)
            except pynvml.NVMLError:
                pass

            # Fan speed (duty cycle %)
            try:
                thermal.gpu_fan_duty_pct = float(pynvml.nvmlDeviceGetFanSpeed(handle))
            except pynvml.NVMLError:
                pass

            # Memory junction temperature (Ampere/Ada cards only)
            try:
                mem_temp = pynvml.nvmlDeviceGetTemperature(handle, 2)  # 2 = MEMORY
                thermal.gpu_memory_temp_c = float(mem_temp)
            except (pynvml.NVMLError, Exception):  # noqa: BLE001
                pass

        except Exception as exc:  # noqa: BLE001
            logger.error("GPU thermal collection failed for index %d: %s", gpu_index, exc)

        return thermal

    def shutdown(self) -> None:
        """Release NVML resources. Call when the ingestion loop exits."""
        if self._nvml_initialized:
            try:
                import pynvml  # type: ignore[import]
                pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass


# =============================================================================
# 4. MEMORY (RAM) COLLECTOR
# =============================================================================

class MemoryCollector:
    """
    Collects RAM utilization and ECC error counters.

    ECC data requires either:
      a) edac-utils installed (Linux EDAC driver framework), or
      b) dmidecode with root privileges.

    Falls back to zeros if ECC data is unavailable (non-ECC systems).
    """

    def collect(self) -> MemoryMetrics:
        """
        Read RAM metrics.

        Returns:
            MemoryMetrics: Populated dataclass with available RAM stats.
        """
        metrics = MemoryMetrics()
        try:
            vm = psutil.virtual_memory()
            metrics.total_gb   = round(vm.total   / (1024 ** 3), 2)
            metrics.used_gb    = round(vm.used    / (1024 ** 3), 2)
            metrics.usage_pct  = round(vm.percent, 2)
        except Exception as exc:  # noqa: BLE001
            logger.error("psutil virtual_memory() failed: %s", exc)

        # ECC counters — attempt EDAC sysfs first
        ce, ue = self._read_edac_ecc_counters()
        metrics.ecc_correctable_errors   = ce
        metrics.ecc_uncorrectable_errors = ue

        return metrics

    def _read_edac_ecc_counters(self) -> tuple[int, int]:
        """
        Read ECC correctable/uncorrectable error counters from the Linux
        EDAC sysfs interface (/sys/bus/platform/drivers/ie31200_edac/).

        EDAC registers one directory per memory controller (mc0, mc1, ...).
        Each controller directory contains per-DIMM subdirectories (dimm0, dimm1, ...).

        Returns:
            tuple[int, int]: (correctable_errors, uncorrectable_errors)
        """
        edac_base = "/sys/bus/platform/drivers"
        mc_paths  = []

        # Locate all memory controller directories
        for root_dir in ["/sys/devices/system/edac/mc", edac_base]:
            if os.path.isdir(root_dir):
                for entry in os.listdir(root_dir):
                    if entry.startswith("mc"):
                        mc_paths.append(os.path.join(root_dir, entry))

        total_ce = 0
        total_ue = 0

        for mc_path in mc_paths:
            # mc-level counters
            for filename, counter_ref in [
                ("ce_count", "ce"),
                ("ue_count", "ue"),
            ]:
                filepath = os.path.join(mc_path, filename)
                if os.path.exists(filepath):
                    try:
                        with open(filepath) as f:
                            val = int(f.read().strip())
                            if counter_ref == "ce":
                                total_ce += val
                            else:
                                total_ue += val
                    except (OSError, ValueError):
                        pass

        return total_ce, total_ue


# =============================================================================
# 5. VIBRATION COLLECTOR
# =============================================================================

class VibrationCollector:
    """
    Collects vibration data for HDD failure prediction.

    Primary method: ADXL345 accelerometer connected via I2C (Raspberry Pi / edge node)
    Fallback method: I/O-based vibration proxy derived from disk seek statistics

    The vibration feature is one of the strongest predictors of imminent HDD failure
    as rotary drive platters are extremely sensitive to rack vibration.
    """

    # I2C address of the ADXL345 accelerometer (0x53 if SDO=HIGH, 0x1D if SDO=LOW)
    ADXL345_I2C_ADDRESS = 0x53

    # Gravity constant for unit conversion
    GRAVITY_MS2 = 9.80665

    def __init__(self, i2c_bus: int = 1) -> None:
        """
        Args:
            i2c_bus: I2C bus number (1 on modern Raspberry Pi, 0 on older models)
        """
        self.i2c_bus = i2c_bus
        self._adxl345_available = self._probe_i2c_device()

    def _probe_i2c_device(self) -> bool:
        """
        Check if the ADXL345 is present on the I2C bus without raising.
        Returns True only if the device responds correctly.
        """
        try:
            import smbus2  # type: ignore[import]
            bus  = smbus2.SMBus(self.i2c_bus)
            devid = bus.read_byte_data(self.ADXL345_I2C_ADDRESS, 0x00)
            bus.close()
            # ADXL345 DEVID register should return 0xE5
            if devid == 0xE5:
                logger.info("ADXL345 accelerometer detected on I2C bus %d", self.i2c_bus)
                return True
            logger.debug("I2C device at 0x%02X returned unexpected DEVID: 0x%02X",
                         self.ADXL345_I2C_ADDRESS, devid)
            return False
        except ImportError:
            logger.info("smbus2 not installed — vibration sensor unavailable")
        except Exception:  # noqa: BLE001
            pass
        return False

    def collect(self) -> tuple[float, float]:
        """
        Read vibration data and return (g-force magnitude, dominant frequency Hz).

        Returns:
            tuple[float, float]: (vibration_g, vibration_hz)
                - vibration_g  : RMS acceleration in g-force units
                - vibration_hz : Estimated dominant frequency in Hz
        """
        if self._adxl345_available:
            return self._read_adxl345()
        return self._io_proxy_vibration()

    def _read_adxl345(self) -> tuple[float, float]:
        """
        Read raw acceleration from ADXL345 registers and compute magnitude.

        ADXL345 register map (full-resolution, ±2g range):
            0x32-0x33: X-axis data
            0x34-0x35: Y-axis data
            0x36-0x37: Z-axis data
        Scale factor: 3.9 mg/LSB in full-resolution mode
        """
        import math
        import smbus2  # type: ignore[import]

        SCALE_FACTOR = 0.0039  # g per LSB

        def twos_complement(val: int, bits: int) -> int:
            if val >= (1 << (bits - 1)):
                val -= 1 << bits
            return val

        try:
            bus = smbus2.SMBus(self.i2c_bus)

            # Wake the ADXL345 (write 0x08 to POWER_CTL register 0x2D)
            bus.write_byte_data(self.ADXL345_I2C_ADDRESS, 0x2D, 0x08)

            # Read 6 bytes starting at DATAX0 (0x32)
            data = bus.read_i2c_block_data(self.ADXL345_I2C_ADDRESS, 0x32, 6)
            bus.close()

            # Combine high and low bytes with two's complement sign handling
            x = twos_complement((data[1] << 8) | data[0], 16) * SCALE_FACTOR
            y = twos_complement((data[3] << 8) | data[2], 16) * SCALE_FACTOR
            z = twos_complement((data[5] << 8) | data[4], 16) * SCALE_FACTOR

            # RMS magnitude excluding gravity (subtract 1g from Z-axis)
            z_corrected = z - 1.0
            magnitude_g = round(math.sqrt(x**2 + y**2 + z_corrected**2), 4)

            # Frequency estimation is not possible from a single sample —
            # return a nominal 12Hz (typical HDD resonance frequency)
            return magnitude_g, 12.0

        except Exception as exc:  # noqa: BLE001
            logger.warning("ADXL345 read failed: %s — using I/O proxy", exc)
            return self._io_proxy_vibration()

    def _io_proxy_vibration(self) -> tuple[float, float]:
        """
        Estimate vibration from disk I/O seek patterns.

        High seek rates and random I/O patterns cause acoustic vibration in HDDs.
        This is a coarse proxy — not suitable for precision vibration analysis,
        but sufficient as a feature for the TSAD anomaly detection module.

        Method:
            - Sample disk I/O counters twice with a short interval
            - High read_count delta with low throughput → high seek rate → vibration proxy
        """
        import time

        try:
            disk_counters_before = psutil.disk_io_counters(perdisk=False)
            time.sleep(0.5)
            disk_counters_after  = psutil.disk_io_counters(perdisk=False)

            if disk_counters_before is None or disk_counters_after is None:
                return 0.0, 0.0

            delta_reads  = disk_counters_after.read_count  - disk_counters_before.read_count
            delta_writes = disk_counters_after.write_count - disk_counters_before.write_count
            delta_bytes  = (disk_counters_after.read_bytes  - disk_counters_before.read_bytes +
                            disk_counters_after.write_bytes - disk_counters_before.write_bytes)

            total_ops = delta_reads + delta_writes

            if total_ops == 0:
                return 0.0, 0.0

            # Seek intensity: high op count + low byte transfer = random seeks
            avg_transfer_size = delta_bytes / total_ops if total_ops > 0 else 0
            seek_intensity = total_ops / (avg_transfer_size + 1)

            # Normalize to a 0–0.05g range (typical idle vs. heavy seek range)
            # This is a proxy, not a calibrated measurement
            estimated_g  = min(0.05, round(seek_intensity * 0.0001, 4))
            estimated_hz = min(80.0, round(total_ops / 10.0, 1))

            return estimated_g, estimated_hz

        except Exception as exc:  # noqa: BLE001
            logger.error("I/O proxy vibration collection failed: %s", exc)
            return 0.0, 0.0


# =============================================================================
# 6. PERFORMANCE METRICS COLLECTOR
# =============================================================================

class PerformanceCollector:
    """
    Collects real-time I/O performance statistics for storage devices.
    Latency and IOPS data are key inputs for the RUL regression model.
    """

    def __init__(self, device_name: Optional[str] = None) -> None:
        """
        Args:
            device_name: Short device name e.g. "sda", "nvme0n1".
                         None collects aggregate across all devices.
        """
        self.device_name = device_name

    def collect(self) -> PerformanceMetrics:
        """
        Sample disk I/O counters and compute derived rate metrics.

        Returns:
            PerformanceMetrics: Populated with current I/O statistics.
        """
        import time

        metrics = PerformanceMetrics()
        try:
            perdisk  = self.device_name is not None
            before   = psutil.disk_io_counters(perdisk=perdisk)
            time.sleep(1.0)  # 1-second sampling window
            after    = psutil.disk_io_counters(perdisk=perdisk)

            if perdisk and self.device_name:
                b = before.get(self.device_name)
                a = after.get(self.device_name)
            else:
                b, a = before, after

            if b is None or a is None:
                return metrics

            # Operations per second over the 1-second window
            metrics.iops_read  = float(a.read_count  - b.read_count)
            metrics.iops_write = float(a.write_count - b.write_count)

            # Throughput in MB/s
            metrics.throughput_read_mbps  = round(
                (a.read_bytes  - b.read_bytes)  / (1024 * 1024), 3)
            metrics.throughput_write_mbps = round(
                (a.write_bytes - b.write_bytes) / (1024 * 1024), 3)

            # Average I/O latency estimate from busy time
            # busy_time (ms) / total_ops = avg latency per op
            total_ops = metrics.iops_read + metrics.iops_write
            if total_ops > 0 and hasattr(a, "busy_time") and hasattr(b, "busy_time"):
                busy_delta = a.busy_time - b.busy_time
                metrics.latency_ms = round(busy_delta / total_ops, 3)

        except Exception as exc:  # noqa: BLE001
            logger.error("Performance collection failed: %s", exc)

        return metrics


# =============================================================================
# 7. ENVIRONMENT COLLECTOR
# =============================================================================

class EnvironmentCollector:
    """
    Collects ambient temperature, fan RPM, PSU voltage from lm-sensors.
    These environmental readings directly affect hardware lifespan and are
    required for the multi-modal failure signature in Module A.
    """

    def collect(self, vibration_g: float = 0.0,
                vibration_hz: float = 0.0) -> EnvironmentMetrics:
        """
        Read environmental metrics and combine with pre-collected vibration data.

        Args:
            vibration_g  : Vibration magnitude from VibrationCollector.collect()
            vibration_hz : Vibration frequency from VibrationCollector.collect()

        Returns:
            EnvironmentMetrics: Populated dataclass.
        """
        env = EnvironmentMetrics(
            rack_vibration_g  = vibration_g,
            rack_vibration_hz = vibration_hz,
        )

        try:
            sensors = psutil.sensors_temperatures()

            # Ambient temperature — prefer acpitz or platform thermal zone
            for key in ["acpitz", "platform", "thinkpad"]:
                entries = sensors.get(key, [])
                if entries:
                    env.ambient_temperature_c = round(entries[0].current, 2)
                    break

        except AttributeError:
            # sensors_temperatures() not available on this OS
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("Environment temperature collection failed: %s", exc)

        try:
            fans = psutil.sensors_fans()
            # Take the first fan reading as chassis fan RPM proxy
            for fan_entries in fans.values():
                if fan_entries:
                    env.chassis_fan_rpm = float(fan_entries[0].current)
                    break
        except AttributeError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fan sensor collection failed: %s", exc)

        return env
