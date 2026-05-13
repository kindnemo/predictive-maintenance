"""
contracts.py — Inter-Stage Data Contracts
Stage 2 → Stage 3 Output Schema

This file defines the canonical output payload that the Stage 2 AI Analytical
Engine publishes to the `hardware-predictions` Kafka topic.

Stage 3 (Command Center & Orchestration) consumes ONLY from this contract.
No Stage 3 code should import from Stage 2 internals — only from this file.

Integration map:
    Stage 1  →  `hardware-telemetry`    topic  →  Stage 2 input
    Stage 2  →  `hardware-predictions`  topic  →  Stage 3 input

Primary keys (consistent with Stage 1 schema):
    device_id  : str  — same device_id as the originating Stage 1 payload
    timestamp  : str  — ISO-8601 UTC, millisecond precision

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


# =============================================================================
# ENUMERATIONS
# =============================================================================

class RiskLevel(str, Enum):
    """
    Coarse risk classification for dashboard colour coding and alert routing.

    CRITICAL : RUL < 48 hours  — immediate intervention required
    WARNING  : RUL 48–168 hrs  — schedule maintenance within the week
    HEALTHY  : RUL > 168 hours — no action needed
    UNKNOWN  : Insufficient data to make a prediction
    """
    CRITICAL = "CRITICAL"
    WARNING  = "WARNING"
    HEALTHY  = "HEALTHY"
    UNKNOWN  = "UNKNOWN"

    @classmethod
    def from_rul_hours(cls, rul_hours: float) -> "RiskLevel":
        if rul_hours < 0:
            return cls.UNKNOWN
        if rul_hours < 48:
            return cls.CRITICAL
        if rul_hours < 168:
            return cls.WARNING
        return cls.HEALTHY


class AnomalyCategory(str, Enum):
    """Classification of detected anomalies for Stage 3 alert routing."""
    NONE            = "NONE"
    THERMAL_SPIKE   = "THERMAL_SPIKE"
    SMART_DEGRADATION = "SMART_DEGRADATION"
    IO_LATENCY      = "IO_LATENCY"
    VIBRATION       = "VIBRATION"
    ECC_ERRORS      = "ECC_ERRORS"
    ZERO_DAY        = "ZERO_DAY"       # Novel fault not in training data


# =============================================================================
# MODEL CONFIDENCE BREAKDOWN
# =============================================================================

@dataclass
class ModelConfidence:
    """
    Per-model confidence scores that feed the ensemble RUL estimate.
    Stage 3 uses these to show which model is driving a given prediction.
    """
    # LSTM temporal model confidence (0–100)
    lstm_confidence_pct:      float = 0.0

    # Survival analysis model confidence (0–100)
    survival_confidence_pct:  float = 0.0

    # TSAD anomaly model confidence (0–100)
    tsad_confidence_pct:      float = 0.0

    # Ensemble weighted confidence (final)
    ensemble_confidence_pct:  float = 0.0

    # Number of timesteps in the input sequence used for this prediction
    sequence_length_used:     int   = 0

    # Whether the model is using a fully-trained checkpoint or fallback heuristics
    using_trained_model:      bool  = False


# =============================================================================
# RAW MODEL OUTPUTS (for explainability in Stage 3)
# =============================================================================

@dataclass
class RawModelOutputs:
    """
    Unprocessed outputs from each sub-model before ensemble weighting.
    Stored for model retraining feedback loop and dashboard explainability.
    """
    # LSTM predicted RUL in hours
    lstm_rul_hours:           float = -1.0

    # Survival analysis predicted RUL in hours (median survival time)
    survival_rul_hours:       float = -1.0

    # Survival analysis predicted failure probability at 48h horizon
    survival_failure_prob_48h: float = 0.0

    # Survival analysis predicted failure probability at 72h horizon
    survival_failure_prob_72h: float = 0.0

    # TSAD reconstruction error (raw, before normalisation)
    tsad_reconstruction_error: float = 0.0

    # Z-score of TSAD error relative to device's rolling baseline
    tsad_z_score:              float = 0.0

    # Most anomalous feature name (for explainability)
    top_anomaly_feature:       str   = ""

    # Health score from the LSTM model (0–100)
    lstm_health_score:         float = 100.0


# =============================================================================
# PRIMARY OUTPUT CONTRACT
# =============================================================================

@dataclass
class PredictionPayload:
    """
    Canonical prediction output from the Stage 2 AI Analytical Engine.

    Published to the `hardware-predictions` Kafka topic.
    Consumed exclusively by Stage 3 (Command Center & Orchestration).

    Primary keys (must match Stage 1 HardwareTelemetryPayload):
        device_id  : str — globally unique asset identifier
        timestamp  : str — ISO-8601 UTC with millisecond precision

    Design contract:
        - All fields have safe defaults so Stage 3 handles partial predictions
        - rul_hours == -1.0 means insufficient data (< minimum sequence length)
        - anomaly_score is normalised to [0, 1] across all devices
        - lead_time_sufficient == True means operators have a 48–72h window
    """

    # -------------------------------------------------------------------------
    # PRIMARY KEYS — must match Stage 1 identifiers
    # -------------------------------------------------------------------------
    device_id:              str
    timestamp:              str

    # -------------------------------------------------------------------------
    # COMPONENT CLASSIFICATION (passed through from Stage 1)
    # -------------------------------------------------------------------------
    component_type:         str    # ComponentType enum value from Stage 1

    # -------------------------------------------------------------------------
    # ENSEMBLE RUL PREDICTION — the primary output
    # -------------------------------------------------------------------------

    # Ensemble Remaining Useful Life estimate in hours
    # -1.0 = insufficient sequence data for prediction
    rul_hours:              float  = -1.0

    # Health score as a percentage (100 = new, 0 = failure imminent)
    # Derived from: health_score = min(100, (rul_hours / MAX_EXPECTED_LIFE) * 100)
    health_score_pct:       float  = 100.0

    # Traffic-light risk classification for dashboard colour coding
    risk_level:             str    = RiskLevel.UNKNOWN.value

    # -------------------------------------------------------------------------
    # ANOMALY DETECTION OUTPUT
    # -------------------------------------------------------------------------

    # Normalised anomaly score [0, 1] — above 0.7 triggers TSAD alert
    anomaly_score:          float  = 0.0

    # True if the TSAD model detected a novel fault pattern (zero-day)
    is_zero_day_fault:      bool   = False

    # Category of the most significant detected anomaly
    anomaly_category:       str    = AnomalyCategory.NONE.value

    # -------------------------------------------------------------------------
    # OPERATIONAL FLAGS — used by Stage 3 orchestration logic
    # -------------------------------------------------------------------------

    # True if rul_hours >= 48 (enough time for proactive intervention)
    lead_time_sufficient:   bool   = False

    # True if Stage 3 should trigger live VM migration (CRITICAL + virtualized)
    trigger_vm_migration:   bool   = False

    # True if Stage 3 should auto-generate a CMMS work order
    trigger_work_order:     bool   = False

    # -------------------------------------------------------------------------
    # EXPLAINABILITY — for dashboard deep-dive panel
    # -------------------------------------------------------------------------

    # Human-readable reason string for the prediction
    # e.g. "Reallocated sector count growing at 3x baseline rate"
    prediction_rationale:   str    = ""

    # Name of the feature with the highest SHAP/importance value
    top_contributing_feature: str  = ""

    # -------------------------------------------------------------------------
    # SUB-MODEL DETAILS
    # -------------------------------------------------------------------------
    confidence:             ModelConfidence   = field(default_factory=ModelConfidence)
    raw_outputs:            RawModelOutputs   = field(default_factory=RawModelOutputs)

    # -------------------------------------------------------------------------
    # PIPELINE METADATA
    # -------------------------------------------------------------------------
    schema_version:         str    = "1.0.0"
    engine_version:         str    = "stage2-v1"
    processing_latency_ms:  float  = 0.0

    # -------------------------------------------------------------------------
    # SERIALIZATION
    # -------------------------------------------------------------------------

    def to_json(self) -> str:
        """Compact JSON for Kafka message value."""
        return json.dumps(asdict(self), default=str, separators=(',', ':'))

    def to_json_pretty(self) -> str:
        """Human-readable JSON for logging."""
        return json.dumps(asdict(self), default=str, indent=2)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, json_str: str) -> "PredictionPayload":
        """Deserialize from Kafka message value. Called by Stage 3 consumer."""
        data = json.loads(json_str)
        return cls(
            device_id               = data["device_id"],
            timestamp               = data["timestamp"],
            component_type          = data["component_type"],
            rul_hours               = data.get("rul_hours", -1.0),
            health_score_pct        = data.get("health_score_pct", 100.0),
            risk_level              = data.get("risk_level", RiskLevel.UNKNOWN.value),
            anomaly_score           = data.get("anomaly_score", 0.0),
            is_zero_day_fault       = data.get("is_zero_day_fault", False),
            anomaly_category        = data.get("anomaly_category", AnomalyCategory.NONE.value),
            lead_time_sufficient    = data.get("lead_time_sufficient", False),
            trigger_vm_migration    = data.get("trigger_vm_migration", False),
            trigger_work_order      = data.get("trigger_work_order", False),
            prediction_rationale    = data.get("prediction_rationale", ""),
            top_contributing_feature= data.get("top_contributing_feature", ""),
            confidence              = ModelConfidence(**data.get("confidence", {})),
            raw_outputs             = RawModelOutputs(**data.get("raw_outputs", {})),
            schema_version          = data.get("schema_version", "1.0.0"),
            engine_version          = data.get("engine_version", "stage2-v1"),
            processing_latency_ms   = data.get("processing_latency_ms", 0.0),
        )

    @staticmethod
    def utc_now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def derive_operational_flags(self) -> None:
        """
        Compute operational flags from the prediction outputs.
        Called after ensemble scoring is complete, before Kafka publish.
        Stage 3 uses these flags to trigger automated actions.
        """
        self.lead_time_sufficient = (0 <= self.rul_hours and self.rul_hours >= 48)
        self.risk_level           = RiskLevel.from_rul_hours(self.rul_hours).value

        # Trigger VM migration: CRITICAL risk with enough lead time
        self.trigger_vm_migration = (
            self.risk_level == RiskLevel.CRITICAL.value
            and self.rul_hours >= 2.0   # at least 2h to execute migration
        )

        # Trigger work order: WARNING or CRITICAL
        self.trigger_work_order = self.risk_level in (
            RiskLevel.CRITICAL.value, RiskLevel.WARNING.value
        )
