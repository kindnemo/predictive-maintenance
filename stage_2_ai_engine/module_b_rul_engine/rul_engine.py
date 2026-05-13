"""
rul_engine.py — Ensemble RUL Forecasting Engine
Module B: RUL Forecasting Engine

Combines LSTM temporal predictions and Weibull survival analysis into a
single ensemble RUL estimate. The ensemble logic:

    1. If LSTM prediction available (sufficient sequence data):
         ensemble_rul = w_lstm * rul_lstm + w_survival * rul_survival
         where w_lstm = 0.65, w_survival = 0.35

    2. If only survival available (device just connected, short history):
         ensemble_rul = rul_survival (with lower confidence)

    3. If LSTM confidence > 0.9 AND survival probability < 0.3:
         ensemble_rul = rul_lstm (LSTM overrides — imminent failure signature)

The RUL engine is the primary interface for the analytical orchestrator.
It accepts a FeatureVector and returns a populated PredictionPayload.

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]

from module_a_preprocessing.feature_engineer import FeatureVector, MAX_LIFE_HOURS
from shared.contracts import (
    ModelConfidence,
    PredictionPayload,
    RawModelOutputs,
    RiskLevel,
)
from module_b_rul_engine.cost_sensitive import AsymmetricRULLoss, CostSensitiveBCELoss
from module_b_rul_engine.lstm_model import LSTMRULModel
from module_b_rul_engine.survival_model import LifelinesAdapter, WeibullAFTModel

logger = logging.getLogger(__name__)

# Ensemble weights
STAGE2_ROOT     = Path(__file__).resolve().parents[1]
LSTM_WEIGHT     = float(os.environ.get("ENSEMBLE_LSTM_WEIGHT",     "0.65"))
SURVIVAL_WEIGHT = float(os.environ.get("ENSEMBLE_SURVIVAL_WEIGHT", "0.35"))

LSTM_CKPT     = os.environ.get(
    "LSTM_CKPT_PATH",
    str(STAGE2_ROOT / "models" / "checkpoints" / "lstm_rul_v1.pt")
)
DEVICE = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"


class RULEngine:
    """
    Ensemble RUL forecasting engine.

    Initialise once per process; call predict() for each incoming FeatureVector.
    Thread-safe for concurrent device predictions.

    Usage:
        engine = RULEngine()
        engine.load_models()
        prediction = engine.predict(feature_vector)
        # prediction is a PredictionPayload ready for Kafka publish
    """

    def __init__(self) -> None:
        self.lstm_model:      Optional[LSTMRULModel]  = None
        self.survival_model:  LifelinesAdapter        = LifelinesAdapter.load()
        self.heuristic_model: WeibullAFTModel         = WeibullAFTModel()
        self._device = DEVICE
        logger.info("RULEngine initialised | device=%s", self._device)

    def load_models(self) -> None:
        """
        Load LSTM and survival model checkpoints from disk.
        Safe to call even if checkpoints do not exist yet
        (heuristic fallbacks engage automatically).
        """
        # --- LSTM ---
        if Path(LSTM_CKPT).exists():
            try:
                self.lstm_model = LSTMRULModel.load(LSTM_CKPT, device=self._device)
                logger.info("LSTM model loaded | params=%d", self.lstm_model.count_parameters())
            except Exception as exc:  # noqa: BLE001
                logger.warning("LSTM load failed: %s — heuristic mode", exc)
        else:
            logger.info("No LSTM checkpoint at %s — heuristic mode", LSTM_CKPT)

        # --- Survival ---
        self.survival_model = LifelinesAdapter.load()

    # =========================================================================
    # PRIMARY INFERENCE METHOD
    # =========================================================================

    def predict(self, fv: FeatureVector) -> PredictionPayload:
        """
        Compute ensemble RUL prediction for a single device.

        Args:
            fv : FeatureVector from Module A feature engineer

        Returns:
            PredictionPayload: Complete prediction ready for Kafka publish
        """
        t_start = time.monotonic()

        payload = PredictionPayload(
            device_id      = fv.device_id,
            timestamp      = PredictionPayload.utc_now(),
            component_type = fv.component_type,
        )

        # --- Insufficient data guard ---
        if not fv.sufficient_data:
            payload.rul_hours              = -1.0
            payload.health_score_pct       = 100.0
            payload.prediction_rationale   = (
                f"Insufficient data: {fv.window_size_used} readings "
                f"(need {60} minimum)"
            )
            payload.confidence.sequence_length_used = fv.window_size_used
            payload.processing_latency_ms = _elapsed_ms(t_start)
            payload.derive_operational_flags()
            return payload

        # --- Module B-1: LSTM prediction ---
        lstm_rul, lstm_confidence, lstm_fail_prob = self._predict_lstm(fv)

        # --- Module B-2: Survival analysis prediction ---
        surv_pred = self._predict_survival(fv)

        # --- Module B-3: Ensemble ---
        ensemble_rul, ensemble_confidence = self._ensemble(
            lstm_rul        = lstm_rul,
            lstm_confidence = lstm_confidence,
            surv_rul        = surv_pred.median_rul_hours,
            surv_confidence = surv_pred.confidence_pct / 100.0,
            surv_fail_48h   = surv_pred.failure_prob_48h,
        )

        # --- Compute health score ---
        max_life = MAX_LIFE_HOURS.get(fv.component_type, 8760.0)
        health_score = min(100.0, max(0.0, (ensemble_rul / max_life) * 100.0))

        # --- Populate payload ---
        payload.rul_hours              = round(ensemble_rul, 2)
        payload.health_score_pct       = round(health_score, 2)
        payload.prediction_rationale   = self._build_rationale(fv, surv_pred, lstm_rul)
        payload.top_contributing_feature = self._top_feature(fv)

        payload.raw_outputs = RawModelOutputs(
            lstm_rul_hours              = round(lstm_rul, 2),
            survival_rul_hours          = round(surv_pred.median_rul_hours, 2),
            survival_failure_prob_48h   = round(surv_pred.failure_prob_48h, 4),
            survival_failure_prob_72h   = round(surv_pred.failure_prob_72h, 4),
            lstm_health_score           = round(100.0 * (1.0 - lstm_fail_prob), 2),
        )

        payload.confidence = ModelConfidence(
            lstm_confidence_pct       = round(lstm_confidence * 100, 2),
            survival_confidence_pct   = round(surv_pred.confidence_pct, 2),
            ensemble_confidence_pct   = round(ensemble_confidence * 100, 2),
            sequence_length_used      = fv.window_size_used,
            using_trained_model       = (self.lstm_model is not None),
        )

        payload.processing_latency_ms = _elapsed_ms(t_start)
        payload.derive_operational_flags()

        logger.debug(
            "RUL prediction | device=%s rul=%.1fh health=%.1f%% risk=%s latency=%.1fms",
            fv.device_id, payload.rul_hours, payload.health_score_pct,
            payload.risk_level, payload.processing_latency_ms
        )

        return payload

    # =========================================================================
    # SUB-MODEL PREDICTIONS
    # =========================================================================

    def _predict_lstm(
        self, fv: FeatureVector
    ) -> tuple[float, float, float]:
        """
        Run LSTM inference on the feature sequence.

        Returns:
            (rul_hours, confidence, failure_probability)
        """
        max_life = MAX_LIFE_HOURS.get(fv.component_type, 8760.0)

        if self.lstm_model is None or len(fv.sequence) == 0:
            # Heuristic: map health score from feature snapshot to RUL
            wear = float(fv.snapshot.get("ssd_wear_pct", 0.0))
            rul_hours = max_life * max(0.0, 1.0 - wear)
            return rul_hours, 0.3, wear

        try:
            self.lstm_model.eval()
            # Reshape: (seq_len, features) → (1, seq_len, features)
            x = torch.tensor(fv.sequence, dtype=torch.float32, device=self._device)
            x = x.unsqueeze(0)

            with torch.no_grad():
                rul_norm, fail_logit, _ = self.lstm_model(x)

            rul_hours    = float(rul_norm.item()) * max_life
            fail_prob    = float(torch.sigmoid(fail_logit).item())
            # Confidence scales with window size (more data = more confident)
            confidence   = min(0.95, fv.window_size_used / 8640.0)

            return rul_hours, confidence, fail_prob

        except Exception as exc:  # noqa: BLE001
            logger.warning("LSTM inference failed for %s: %s", fv.device_id, exc)
            return max_life * 0.5, 0.2, 0.0

    def _predict_survival(self, fv: FeatureVector):
        """Run survival analysis on the feature snapshot."""
        try:
            return self.survival_model.predict(fv.snapshot)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Survival prediction failed: %s", exc)
            return self.heuristic_model.predict(fv.snapshot)

    # =========================================================================
    # ENSEMBLE LOGIC
    # =========================================================================

    def _ensemble(
        self,
        lstm_rul:        float,
        lstm_confidence: float,
        surv_rul:        float,
        surv_confidence: float,
        surv_fail_48h:   float,
    ) -> tuple[float, float]:
        """
        Combine LSTM and survival analysis into a single ensemble estimate.

        Override rules (applied in priority order):
            1. If survival failure prob > 0.9: CRITICAL override → rul = min(lstm, surv, 24h)
            2. If lstm_confidence > 0.8 and lstm_rul < 48: LSTM takes full weight
            3. Otherwise: weighted average by confidence scores

        Returns:
            (ensemble_rul_hours, ensemble_confidence)
        """
        # Guard: both predictions valid
        lstm_valid = lstm_rul >= 0
        surv_valid = surv_rul >= 0

        if not lstm_valid and not surv_valid:
            return -1.0, 0.0

        if not lstm_valid:
            return surv_rul, surv_confidence

        if not surv_valid:
            return lstm_rul, lstm_confidence

        # Override 1: imminent failure from survival model
        if surv_fail_48h > 0.90:
            rul = min(lstm_rul, surv_rul, 24.0)
            return rul, max(lstm_confidence, surv_confidence)

        # Override 2: high-confidence LSTM detects imminent failure
        if lstm_confidence > 0.8 and lstm_rul < 48.0:
            return lstm_rul, lstm_confidence

        # Default: confidence-weighted average
        total_conf = lstm_confidence * LSTM_WEIGHT + surv_confidence * SURVIVAL_WEIGHT
        if total_conf < 1e-6:
            return (lstm_rul + surv_rul) / 2.0, 0.3

        w_lstm = (lstm_confidence * LSTM_WEIGHT) / total_conf
        w_surv = (surv_confidence * SURVIVAL_WEIGHT) / total_conf

        ensemble_rul  = w_lstm * lstm_rul + w_surv * surv_rul
        ensemble_conf = (lstm_confidence + surv_confidence) / 2.0

        return ensemble_rul, ensemble_conf

    # =========================================================================
    # EXPLAINABILITY HELPERS
    # =========================================================================

    def _top_feature(self, fv: FeatureVector) -> str:
        """Identify the feature with the highest normalised value (most stressed)."""
        if not fv.snapshot or not fv.feature_names:
            return ""
        vals = {k: abs(float(fv.snapshot.get(k, 0.0))) for k in fv.feature_names}
        return max(vals, key=vals.get, default="")

    def _build_rationale(self, fv, surv_pred, lstm_rul: float) -> str:
        """Build a human-readable rationale string for the dashboard."""
        parts = []

        reallocated = float(fv.snapshot.get("reallocated_sectors_raw", 0))
        if reallocated > 0:
            parts.append(f"{int(reallocated)} reallocated sector(s) detected")

        wear = float(fv.snapshot.get("ssd_wear_pct", 0.0))
        if wear > 50.0:
            parts.append(f"SSD wear at {wear:.0f}%")

        cpu_zscore = abs(float(fv.snapshot.get("cpu_temp_zscore", 0.0)))
        if cpu_zscore > 0.6:
            parts.append(f"CPU temperature {cpu_zscore:.1f}σ above baseline")

        if surv_pred.failure_prob_48h > 0.3:
            parts.append(
                f"Survival model: {surv_pred.failure_prob_48h*100:.0f}% "
                f"failure probability within 48h"
            )

        if not parts:
            if lstm_rul > 1000:
                parts.append("All telemetry within normal operational range")
            else:
                parts.append("Multiple degradation indicators trending upward")

        return "; ".join(parts)


# =============================================================================
# TRAINING PIPELINE
# =============================================================================

class RULTrainer:
    """
    Offline training pipeline for the LSTM RUL model.

    Uses cost-sensitive loss functions to handle the 99:1 class imbalance.
    Saves a checkpoint after each epoch if validation loss improves.

    Usage:
        trainer = RULTrainer(model)
        trainer.train(train_loader, val_loader, epochs=50)
    """

    def __init__(
        self,
        model:      LSTMRULModel,
        lr:         float = 1e-3,
        max_rul:    float = 8760.0,
    ) -> None:
        self.model   = model.to(DEVICE)
        self.max_rul = max_rul

        # Optimiser with weight decay for regularisation
        self.optimiser = torch.optim.AdamW(
            model.parameters(),
            lr           = lr,
            weight_decay = 1e-4,
        )

        # Learning rate scheduler: reduce on plateau
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser,
            mode     = "min",
            factor   = 0.5,
            patience = 5,
            verbose  = True,
        )

        # Cost-sensitive loss functions
        self.rul_loss  = AsymmetricRULLoss(alpha=1.0, beta=2.0, max_rul=max_rul)
        self.fail_loss = CostSensitiveBCELoss(fn_weight=99.0, fp_weight=1.0)

        # Auxiliary loss weight (rul_loss + lambda * fail_loss)
        self.auxiliary_lambda = 0.3

        self._best_val_loss = float("inf")

    def train(
        self,
        train_loader,
        val_loader,
        epochs:    int   = 50,
        ckpt_path: str   = LSTM_CKPT,
        early_stop: int  = 10,
    ) -> dict:
        """
        Train the LSTM with cost-sensitive loss for the specified epochs.

        Args:
            train_loader : PyTorch DataLoader — yields (sequence, rul, label)
            val_loader   : Validation DataLoader
            epochs       : Maximum training epochs
            ckpt_path    : Path to save best checkpoint
            early_stop   : Stop if val_loss doesn't improve for N epochs

        Returns:
            dict: Training history {train_loss, val_loss, epochs_run}
        """
        history = {"train_loss": [], "val_loss": [], "epochs_run": 0}
        no_improve = 0

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss   = self._val_epoch(val_loader)

            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["epochs_run"] = epoch

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | lr=%.2e",
                epoch, epochs, train_loss, val_loss,
                self.optimiser.param_groups[0]["lr"]
            )

            # Save best checkpoint
            if val_loss < self._best_val_loss:
                self._best_val_loss = val_loss
                self.model.save(ckpt_path)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= early_stop:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        return history

    def _train_epoch(self, loader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch in loader:
            sequences, rul_targets, fail_labels = batch
            sequences   = sequences.to(DEVICE)
            rul_targets = rul_targets.to(DEVICE)
            fail_labels = fail_labels.to(DEVICE)

            self.optimiser.zero_grad()

            rul_pred, fail_logit, _ = self.model(sequences)

            # Combined cost-sensitive loss
            loss_rul  = self.rul_loss(rul_pred.squeeze(), rul_targets)
            loss_fail = self.fail_loss(fail_logit.squeeze(), fail_labels)
            loss      = loss_rul + self.auxiliary_lambda * loss_fail

            loss.backward()
            # Gradient clipping prevents exploding gradients in LSTM
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimiser.step()

            total_loss += loss.item()
            n_batches  += 1

        return total_loss / max(1, n_batches)

    def _val_epoch(self, loader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        with torch.no_grad():
            for batch in loader:
                sequences, rul_targets, fail_labels = batch
                sequences   = sequences.to(DEVICE)
                rul_targets = rul_targets.to(DEVICE)
                fail_labels = fail_labels.to(DEVICE)

                rul_pred, fail_logit, _ = self.model(sequences)
                loss_rul  = self.rul_loss(rul_pred.squeeze(), rul_targets)
                loss_fail = self.fail_loss(fail_logit.squeeze(), fail_labels)
                loss      = loss_rul + self.auxiliary_lambda * loss_fail

                total_loss += loss.item()
                n_batches  += 1

        return total_loss / max(1, n_batches)


# =============================================================================
# UTILITIES
# =============================================================================

def _elapsed_ms(t_start: float) -> float:
    return round((time.monotonic() - t_start) * 1000.0, 2)
