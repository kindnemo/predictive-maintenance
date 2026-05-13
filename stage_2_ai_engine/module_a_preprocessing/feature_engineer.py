"""
feature_engineer.py — Feature Engineering Pipeline
Module A: Data Preprocessing & Feature Engineering

Transforms raw telemetry windows into structured FeatureVector objects
ready for consumption by the LSTM and Survival Analysis models in Module B.

Features engineered (15 total per timestep):
    Thermal group (3):
        1.  cpu_temp_c                  — raw CPU package temperature
        2.  cpu_temp_rolling_avg_24h    — 24-hour rolling mean (primary RUL feature)
        3.  cpu_temp_zscore             — Z-score vs 12-hour baseline

    S.M.A.R.T. group (5):
        4.  reallocated_sectors         — raw count (any growth = alert)
        5.  reallocated_sectors_rate    — delta per hour (degradation velocity)
        6.  pending_sectors             — unstable sectors awaiting reallocation
        7.  smart_temp_zscore           — drive temperature Z-score
        8.  ssd_wear_pct                — 100 - ssd_life_left_pct (wear consumed)

    Performance group (3):
        9.  latency_ms                  — raw I/O latency
        10. latency_rolling_avg_24h     — 24-hour rolling mean latency
        11. latency_zscore              — Z-score vs 12-hour baseline

    Memory group (2):
        12. ram_usage_pct               — memory utilization percentage
        13. ecc_error_rate              — ECC correctable errors per hour

    Environment group (2):
        14. vibration_g                 — acceleration magnitude
        15. ambient_temp_delta          — deviation from 24h ambient average

The output FeatureVector is consumed by:
    - Module B LSTM: uses the full 15-feature sequence tensor
    - Module B Survival: uses the scalar snapshot features
    - Module C TSAD: uses the full sequence for reconstruction

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .feature_store import (
    BASELINE_WINDOW,
    MAX_WINDOW_SIZE,
    MIN_SEQUENCE_LENGTH,
    FeatureStore,
    RawReading,
)

logger = logging.getLogger(__name__)

# Number of engineered features per timestep — must match LSTM input_size
N_FEATURES = 15

# Maximum expected life (hours) per component type for health score normalisation
MAX_LIFE_HOURS: dict[str, float] = {
    "HDD": 43_800.0,   # 5 years
    "SSD": 52_560.0,   # 6 years
    "CPU": 87_600.0,   # 10 years
    "GPU": 52_560.0,   # 6 years
    "RAM": 87_600.0,   # 10 years
}


# =============================================================================
# FEATURE VECTOR — output of this module, input to Module B
# =============================================================================

@dataclass
class FeatureVector:
    """
    Engineered feature snapshot for a single device at a single timestamp.

    The `sequence` field is the primary input tensor to the LSTM model:
        shape: (seq_len, N_FEATURES) = (variable, 15)
        dtype: float32

    The `snapshot` dict is the flattened current-timestep features for
    the Survival Analysis model (which doesn't use sequences).
    """
    device_id:          str
    timestamp:          str
    component_type:     str

    # Full sequence tensor: shape (seq_len, 15), ordered oldest → newest
    # seq_len varies per device based on available window data
    sequence:           np.ndarray = field(default_factory=lambda: np.zeros((0, N_FEATURES), dtype=np.float32))

    # Current-timestep scalar features for survival analysis
    snapshot:           dict       = field(default_factory=dict)

    # How many raw readings contributed to this feature vector
    window_size_used:   int        = 0

    # True if window_size_used >= MIN_SEQUENCE_LENGTH
    sufficient_data:    bool       = False

    # Feature column names (for explainability / SHAP)
    feature_names:      list[str]  = field(default_factory=list)


# =============================================================================
# FEATURE ENGINEER
# =============================================================================

class FeatureEngineer:
    """
    Computes engineered features from the rolling window in FeatureStore.

    Called on every new telemetry reading. Returns a FeatureVector that
    is immediately passed to the AI engine in Module B.

    Usage:
        store    = FeatureStore()
        engineer = FeatureEngineer(store)
        reading  = RawReading(payload)
        store.append(reading)
        fv       = engineer.compute(reading.device_id)
        # fv.sequence → LSTM input tensor
        # fv.snapshot → Survival analysis features
    """

    FEATURE_NAMES = [
        # Thermal
        "cpu_temp_c",
        "cpu_temp_rolling_avg_24h",
        "cpu_temp_zscore",
        # S.M.A.R.T.
        "reallocated_sectors",
        "reallocated_sectors_rate",
        "pending_sectors",
        "smart_temp_zscore",
        "ssd_wear_pct",
        # Performance
        "latency_ms",
        "latency_rolling_avg_24h",
        "latency_zscore",
        # Memory
        "ram_usage_pct",
        "ecc_error_rate",
        # Environment
        "vibration_g",
        "ambient_temp_delta",
    ]

    def __init__(self, store: FeatureStore) -> None:
        assert len(self.FEATURE_NAMES) == N_FEATURES, \
            f"Feature count mismatch: {len(self.FEATURE_NAMES)} != {N_FEATURES}"
        self.store = store

    def compute(
        self,
        device_id: str,
        sequence_length: Optional[int] = None,
    ) -> FeatureVector:
        """
        Compute engineered features for a device from its rolling window.

        Args:
            device_id       : Target device (Stage 1 primary key)
            sequence_length : Override default window size for LSTM input.
                              None = use full available window.

        Returns:
            FeatureVector: Ready for Module B consumption.
                           fv.sufficient_data is False if window too small.
        """
        window = self.store.get_window(device_id, size=sequence_length or MAX_WINDOW_SIZE)
        n      = len(window)

        fv = FeatureVector(
            device_id      = device_id,
            timestamp      = window[-1].timestamp if window else "",
            component_type = window[-1].component_type if window else "UNKNOWN",
            feature_names  = self.FEATURE_NAMES,
            window_size_used = n,
            sufficient_data  = n >= MIN_SEQUENCE_LENGTH,
        )

        if n < 2:
            logger.debug("Insufficient data for %s (%d readings)", device_id, n)
            fv.sequence = np.zeros((n or 1, N_FEATURES), dtype=np.float32)
            return fv

        # Build a DataFrame from the window for vectorised Pandas operations
        df = self._window_to_dataframe(window)

        # --- Compute all features ---
        df = self._add_thermal_features(df)
        df = self._add_smart_features(df)
        df = self._add_performance_features(df)
        df = self._add_memory_features(df)
        df = self._add_environment_features(df)

        # --- Fill any remaining NaN from window edges ---
        df[self.FEATURE_NAMES] = df[self.FEATURE_NAMES].fillna(0.0)

        # --- Clip extreme values (sensor glitches) ---
        df = self._clip_outliers(df)

        # --- Normalise to [0, 1] range ---
        df = self._normalise(df)

        # --- Build output tensors ---
        fv.sequence = df[self.FEATURE_NAMES].values.astype(np.float32)
        fv.snapshot = self._build_snapshot(df)

        return fv

    # =========================================================================
    # FEATURE COMPUTATION METHODS
    # =========================================================================

    def _window_to_dataframe(self, window: list[RawReading]) -> pd.DataFrame:
        """Convert the rolling window list into a Pandas DataFrame."""
        records = [r.to_dict() for r in window]
        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def _add_thermal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature 1: cpu_temp_c — raw value (already in df)
        Feature 2: cpu_temp_rolling_avg_24h — rolling mean over full 24h window
        Feature 3: cpu_temp_zscore — deviation from 12h baseline
        """
        # Feature 2: 24-hour rolling average
        # min_periods=1 ensures we get a value even with a partial window
        df["cpu_temp_rolling_avg_24h"] = (
            df["cpu_temp_c"]
            .rolling(window=MAX_WINDOW_SIZE, min_periods=1)
            .mean()
        )

        # Feature 3: Z-score vs 12-hour (BASELINE_WINDOW) rolling baseline
        df["cpu_temp_zscore"] = self._rolling_zscore(
            df["cpu_temp_c"], window=BASELINE_WINDOW
        )

        return df

    def _add_smart_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature 4: reallocated_sectors — raw count
        Feature 5: reallocated_sectors_rate — growth rate per hour
        Feature 6: pending_sectors — raw count
        Feature 7: smart_temp_zscore — Z-score of drive temperature
        Feature 8: ssd_wear_pct — wear consumed (100 - life_left_pct)
        """
        # Feature 5: degradation rate = diff over time
        # diff() gives per-reading delta; divide by hours between readings
        df["reallocated_sectors_rate"] = (
            df["reallocated_sectors"]
            .diff()
            .fillna(0.0)
            .clip(lower=0)   # sectors can only grow; negative diffs = counter reset
        )

        # Feature 7: drive temperature Z-score
        df["smart_temp_zscore"] = self._rolling_zscore(
            df["smart_temp_c"], window=BASELINE_WINDOW
        )

        # Feature 8: wear consumed = 100 - SSD life left
        df["ssd_wear_pct"] = (100.0 - df["ssd_life_left_pct"]).clip(0, 100)

        return df

    def _add_performance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature 9:  latency_ms — raw I/O latency
        Feature 10: latency_rolling_avg_24h — 24h rolling mean
        Feature 11: latency_zscore — deviation from 12h baseline
        """
        df["latency_rolling_avg_24h"] = (
            df["latency_ms"]
            .rolling(window=MAX_WINDOW_SIZE, min_periods=1)
            .mean()
        )

        df["latency_zscore"] = self._rolling_zscore(
            df["latency_ms"], window=BASELINE_WINDOW
        )

        return df

    def _add_memory_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature 12: ram_usage_pct — already in df
        Feature 13: ecc_error_rate — ECC correctable errors per hour
        """
        # Rate of ECC error growth — a non-zero rate is a critical leading indicator
        df["ecc_error_rate"] = (
            df["ecc_correctable"]
            .diff()
            .fillna(0.0)
            .clip(lower=0)
        )

        return df

    def _add_environment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Feature 14: vibration_g — already in df
        Feature 15: ambient_temp_delta — deviation from 24h ambient average
        """
        ambient_avg = (
            df["ambient_temp_c"]
            .rolling(window=MAX_WINDOW_SIZE, min_periods=1)
            .mean()
        )
        df["ambient_temp_delta"] = df["ambient_temp_c"] - ambient_avg

        return df

    # =========================================================================
    # STATISTICAL HELPERS
    # =========================================================================

    @staticmethod
    def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
        """
        Calculate rolling Z-score: (x - rolling_mean) / rolling_std

        Uses min_periods=2 to avoid dividing by zero at the start of a window.
        Returns 0.0 where standard deviation is zero (constant signal).

        This is the core anomaly detection signal — values > 3 or < -3
        indicate statistically significant deviations from the baseline.
        """
        rolling = series.rolling(window=window, min_periods=2)
        mean    = rolling.mean()
        std     = rolling.std()

        # Safe division: replace 0 std with NaN, then fill with 0
        zscore = (series - mean) / std.replace(0.0, float("nan"))
        return zscore.fillna(0.0)

    @staticmethod
    def _clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clip physically impossible sensor values.
        These arise from transient sensor glitches and would corrupt the LSTM.
        """
        clips = {
            "cpu_temp_c":                (0.0,   150.0),
            "cpu_temp_rolling_avg_24h":  (0.0,   150.0),
            "cpu_temp_zscore":           (-10.0,  10.0),
            "reallocated_sectors":       (0.0, 65535.0),
            "reallocated_sectors_rate":  (0.0,  1000.0),
            "pending_sectors":           (0.0, 65535.0),
            "smart_temp_zscore":         (-10.0,  10.0),
            "ssd_wear_pct":              (0.0,   100.0),
            "latency_ms":                (0.0, 10000.0),
            "latency_rolling_avg_24h":   (0.0, 10000.0),
            "latency_zscore":            (-10.0,  10.0),
            "ram_usage_pct":             (0.0,   100.0),
            "ecc_error_rate":            (0.0, 10000.0),
            "vibration_g":               (0.0,    10.0),
            "ambient_temp_delta":        (-50.0,  50.0),
        }
        for col, (lo, hi) in clips.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=lo, upper=hi)
        return df

    @staticmethod
    def _normalise(df: pd.DataFrame) -> pd.DataFrame:
        """
        Min-max normalise each feature column to [0, 1].

        In production these bounds would come from a fitted scaler saved
        alongside the model checkpoint. Here we use the window's own range
        as a self-normalising approach suitable for online inference.

        Note: Z-score features have a natural scale of ~[-3, 3] so they are
        normalised to [0, 1] by mapping: (z + 3) / 6
        """
        zscore_cols = ["cpu_temp_zscore", "smart_temp_zscore", "latency_zscore"]
        for col in zscore_cols:
            if col in df.columns:
                df[col] = (df[col] + 3.0) / 6.0
                df[col] = df[col].clip(0.0, 1.0)

        # Min-max for the remaining features
        standard_cols = [c for c in FeatureEngineer.FEATURE_NAMES if c not in zscore_cols]
        for col in standard_cols:
            if col in df.columns:
                col_min = df[col].min()
                col_max = df[col].max()
                rng = col_max - col_min
                if rng > 1e-8:
                    df[col] = (df[col] - col_min) / rng
                else:
                    # Constant signal — normalise to 0 (no information)
                    df[col] = 0.0

        return df

    def _build_snapshot(self, df: pd.DataFrame) -> dict:
        """
        Extract the last row as a flat dict of scalar features.
        Used by Module B Survival Analysis (operates on scalars, not sequences).
        """
        last = df[self.FEATURE_NAMES].iloc[-1]
        snapshot = last.to_dict()

        # Add raw scalar values for Survival Analysis (before normalisation)
        raw_last = df.iloc[-1]
        snapshot["power_on_hours_raw"]       = float(raw_last.get("power_on_hours", 0))
        snapshot["reallocated_sectors_raw"]  = float(raw_last.get("reallocated_sectors", 0))
        snapshot["ssd_life_left_pct_raw"]    = float(raw_last.get("ssd_life_left_pct", 100))
        snapshot["cpu_temp_raw"]             = float(raw_last.get("cpu_temp_c", 0))

        return snapshot
