"""
cost_sensitive.py — Cost-Sensitive Learning for Class Imbalance
Module B: RUL Forecasting Engine

Hardware failures occur in < 1% of operational data, creating extreme class
imbalance. Standard loss functions optimise for accuracy and learn to always
predict "healthy" — achieving 99% accuracy while missing every real failure.

This module implements three complementary strategies:

Strategy 1 — AsymmetricRULLoss
    For RUL regression: penalises under-predictions (model says "50 hours left"
    when only 10 remain) far more heavily than over-predictions. Missing a
    failure is catastrophic; predicting maintenance slightly early is acceptable.

Strategy 2 — CostSensitiveBCELoss
    For binary failure classification: applies class weights inversely
    proportional to class frequency. With 1% failure rate:
        - Failure (minority) weight = 99.0
        - Healthy  (majority) weight =  1.0
    This forces the model to treat each failure example as 99 healthy examples.

Strategy 3 — FocalLoss
    Dynamically down-weights easy (healthy) examples and focuses training
    on hard (near-failure) examples. Combines class weighting with a
    modulating factor γ that reduces the loss for well-classified examples.

Reference:
    Lin et al. (2017) "Focal Loss for Dense Object Detection"
    Equation: FL(p_t) = -α_t(1 - p_t)^γ log(p_t)

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    nn    = None  # type: ignore[assignment]
    F     = None  # type: ignore[assignment]


# =============================================================================
# STRATEGY 1 — ASYMMETRIC RUL LOSS (for regression)
# =============================================================================

class AsymmetricRULLoss(nn.Module if TORCH_AVAILABLE else object):
    """
    Asymmetric Huber loss for RUL regression.

    Under-predictions (predicting less remaining life than actual) are penalised
    with weight alpha. Over-predictions (predicting more life than remains) are
    penalised with weight beta.

    For safety-critical predictive maintenance:
        alpha (under-prediction penalty) = 1.0  — we predicted too little life
        beta  (over-prediction penalty)  = 2.0  — we predicted too much life
                                                   → missed an imminent failure

    RUL values are normalised to [0, 1] before loss computation:
        normalised_rul = raw_rul_hours / MAX_RUL_HOURS

    Args:
        alpha     : Penalty weight for under-predictions (pred < true). Default 1.0
        beta      : Penalty weight for over-predictions  (pred > true). Default 2.0
        delta     : Huber delta — threshold between L1 and L2 region. Default 0.1
        max_rul   : Normalisation constant (max expected RUL in hours). Default 8760
    """

    def __init__(
        self,
        alpha:   float = 1.0,
        beta:    float = 2.0,
        delta:   float = 0.1,
        max_rul: float = 8760.0,
    ) -> None:
        super().__init__()
        self.alpha   = alpha
        self.beta    = beta
        self.delta   = delta
        self.max_rul = max_rul

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute asymmetric Huber loss.

        Args:
            pred   : Predicted RUL (hours), shape (batch,) or (batch, 1)
            target : True RUL (hours),      shape (batch,) or (batch, 1)

        Returns:
            torch.Tensor: Scalar mean loss value
        """
        pred   = pred.view(-1)
        target = target.view(-1)

        # Normalise both to [0, 1]
        pred_n   = pred   / self.max_rul
        target_n = target / self.max_rul

        error = pred_n - target_n   # positive = over-prediction, negative = under

        # Asymmetric Huber: different weights for each sign
        abs_error = error.abs()
        huber = torch.where(
            abs_error <= self.delta,
            0.5 * error ** 2,
            self.delta * (abs_error - 0.5 * self.delta),
        )

        # Apply asymmetric weights
        weights = torch.where(
            error > 0,                          # over-prediction: pred > true
            torch.full_like(error, self.beta),  # → higher penalty
            torch.full_like(error, self.alpha), # under-prediction: pred < true
        )

        return (weights * huber).mean()


# =============================================================================
# STRATEGY 2 — COST-SENSITIVE BCE LOSS (for binary failure classification)
# =============================================================================

class CostSensitiveBCELoss(nn.Module if TORCH_AVAILABLE else object):
    """
    Binary cross-entropy loss with asymmetric class weights.

    Designed for the extreme 99:1 healthy-to-failure imbalance in hardware
    telemetry. The fn_weight parameter (false negative weight) directly
    controls how aggressively the model is penalised for missing real failures.

    Mathematical formulation:
        L = -(fn_weight * y * log(p) + fp_weight * (1-y) * log(1-p))

    Where:
        y  = true label (1 = failure, 0 = healthy)
        p  = predicted failure probability
        fn_weight = cost of missing a real failure (False Negative)
        fp_weight = cost of raising a false alarm  (False Positive)

    Default fn_weight=99 reflects the 1% failure rate:
        Each real failure should count as 99 healthy examples in training.

    Args:
        fn_weight : Weight for false negatives (missed failures). Default 99.0
        fp_weight : Weight for false positives (false alarms).    Default 1.0
        reduction : 'mean' | 'sum' | 'none'. Default 'mean'
    """

    def __init__(
        self,
        fn_weight: float = 99.0,
        fp_weight: float = 1.0,
        reduction: str   = "mean",
    ) -> None:
        super().__init__()
        self.fn_weight = fn_weight
        self.fp_weight = fp_weight
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute cost-sensitive binary cross-entropy.

        Args:
            pred   : Raw logits or probabilities, shape (batch,)
            target : Binary labels {0, 1},         shape (batch,)

        Returns:
            torch.Tensor: Scalar (or per-sample if reduction='none') loss
        """
        pred   = pred.view(-1)
        target = target.view(-1).float()

        # Convert logits to probabilities if values are outside [0, 1]
        if pred.min() < 0 or pred.max() > 1:
            prob = torch.sigmoid(pred)
        else:
            prob = pred

        # Clamp for numerical stability
        prob = prob.clamp(1e-7, 1 - 1e-7)

        # Asymmetric cross-entropy
        loss = -(
            self.fn_weight * target       * torch.log(prob) +
            self.fp_weight * (1 - target) * torch.log(1 - prob)
        )

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# =============================================================================
# STRATEGY 3 — FOCAL LOSS (for TSAD anomaly detection head)
# =============================================================================

class FocalLoss(nn.Module if TORCH_AVAILABLE else object):
    """
    Focal loss for binary anomaly classification.

    Builds on CostSensitiveBCELoss by adding a modulating factor (1-p_t)^γ
    that reduces the contribution of easy (correctly classified, high-confidence)
    examples. This focuses gradient updates on the hard, near-failure examples
    where the model is uncertain.

    Combined formulation:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Where:
        α_t = class weight (fn_weight for failures, fp_weight for healthy)
        γ   = focusing parameter — 0 reduces to weighted CE, 2 is typical

    Args:
        alpha : Class weight for the positive (failure) class.  Default 0.99
        gamma : Focusing parameter γ.                           Default 2.0
        reduction : 'mean' | 'sum' | 'none'.                   Default 'mean'
    """

    def __init__(
        self,
        alpha:     float = 0.99,
        gamma:     float = 2.0,
        reduction: str   = "mean",
    ) -> None:
        super().__init__()
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            pred   : Raw logits, shape (batch,)
            target : Binary labels {0, 1}, shape (batch,)

        Returns:
            torch.Tensor: Scalar (or per-sample) loss
        """
        pred   = pred.view(-1)
        target = target.view(-1).float()

        prob    = torch.sigmoid(pred)
        prob    = prob.clamp(1e-7, 1 - 1e-7)

        # p_t: probability of the true class
        p_t     = torch.where(target == 1, prob, 1 - prob)

        # α_t: class weight for the true class
        alpha_t = torch.where(
            target == 1,
            torch.full_like(target, self.alpha),
            torch.full_like(target, 1 - self.alpha),
        )

        # Focal modulating factor
        focal_weight = (1 - p_t) ** self.gamma

        # Combined focal loss
        loss = -alpha_t * focal_weight * torch.log(p_t)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# =============================================================================
# CLASS WEIGHT CALCULATOR — utility for DataLoader sampler
# =============================================================================

def compute_class_weights(
    labels:     list[int],
    n_classes:  int = 2,
    device:     str = "cpu",
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for use in loss functions
    or WeightedRandomSampler.

    For a dataset with 9900 healthy (0) and 100 failure (1) samples:
        weight[0] = total / (n_classes * count[0]) = 10000 / (2 * 9900) ≈ 0.505
        weight[1] = total / (n_classes * count[1]) = 10000 / (2 *  100) ≈ 50.0

    Args:
        labels    : List of integer class labels
        n_classes : Number of classes (2 for binary)
        device    : Torch device string

    Returns:
        torch.Tensor: Weight per class, shape (n_classes,)
    """
    import numpy as np

    counts = np.bincount(labels, minlength=n_classes).astype(float)
    total  = counts.sum()

    # Guard against zero-count classes
    counts = np.where(counts == 0, 1.0, counts)
    weights = total / (n_classes * counts)

    return torch.tensor(weights, dtype=torch.float32, device=device)


def get_sample_weights(
    labels:  list[int],
    device:  str = "cpu",
) -> torch.Tensor:
    """
    Compute per-sample weights for PyTorch WeightedRandomSampler.
    Ensures each training batch has an equal proportion of failure examples
    despite the 99:1 imbalance in the raw dataset.

    Usage:
        weights = get_sample_weights(labels)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights))
        loader  = DataLoader(dataset, sampler=sampler, batch_size=64)

    Args:
        labels : Per-sample integer labels (0 = healthy, 1 = failure)
        device : Torch device string

    Returns:
        torch.Tensor: Per-sample weight, shape (n_samples,)
    """
    class_weights = compute_class_weights(labels, device=device)
    return torch.tensor(
        [class_weights[label].item() for label in labels],
        dtype=torch.float32,
        device=device,
    )
