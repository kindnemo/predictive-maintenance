"""
lstm_model.py — LSTM Temporal RUL Forecasting Model
Module B: RUL Forecasting Engine

Architecture:
    Input  → Bidirectional LSTM (2 layers) → Temporal Attention
           → Fully Connected (128→64→1) → RUL (hours)

Design choices:
    - Bidirectional LSTM: captures both forward degradation trends AND
      backward context (e.g. temperature spikes followed by recovery)
    - Temporal Attention: weighted pooling over hidden states forces the
      model to focus on the most anomalous timesteps in the window
    - Dropout (0.3): prevents overfitting on the small failure-event set
    - Layer normalisation: stabilises training with highly variable telemetry
    - Dual-head output: primary RUL regression + auxiliary failure
      classification head that feeds the CostSensitiveBCELoss

Input tensor dimensions:
    (batch_size, seq_len, input_size)
    where:
        batch_size = configurable (default 32)
        seq_len    = variable per device (min 60, max 8640)
        input_size = N_FEATURES = 15

Output:
    rul_pred  : (batch_size, 1)   — predicted RUL in normalised [0,1] units
    fail_prob : (batch_size, 1)   — failure probability [0,1] for the BCE head

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]
    F  = None     # type: ignore[assignment]

from module_a_preprocessing.feature_engineer import N_FEATURES

logger = logging.getLogger(__name__)

# Default model hyperparameters (overridden by .env)
HIDDEN_SIZE   = int(os.environ.get("LSTM_HIDDEN_SIZE",  "128"))
NUM_LAYERS    = int(os.environ.get("LSTM_NUM_LAYERS",   "2"))
DROPOUT       = float(os.environ.get("LSTM_DROPOUT",    "0.3"))
BIDIRECTIONAL = os.environ.get("LSTM_BIDIRECTIONAL", "true").lower() == "true"


# =============================================================================
# TEMPORAL ATTENTION MECHANISM
# =============================================================================

class TemporalAttention(nn.Module if TORCH_AVAILABLE else object):
    """
    Scaled dot-product attention over the LSTM hidden state sequence.

    Given hidden states H ∈ (batch, seq_len, hidden_dim), computes a
    context vector c = Σ α_t h_t where α_t = softmax(score(h_t)).

    The attention scores are computed by a single linear layer:
        score(h_t) = W_a · h_t + b_a    ∈ ℝ
        α = softmax(scores)              ∈ (batch, seq_len)
        c = Σ α_t h_t                   ∈ (batch, hidden_dim)

    This focuses the RUL prediction on the most anomalous timesteps in the
    window (e.g. a sudden temperature spike 6 hours before failure).
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attention_linear = nn.Linear(hidden_dim, 1, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,  # (batch, seq_len, hidden_dim)
        mask: Optional[torch.Tensor] = None,  # (batch, seq_len) bool, True = padded
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states : LSTM output, shape (batch, seq_len, hidden_dim)
            mask          : Optional padding mask (True = ignore)

        Returns:
            context_vector : Attended summary, shape (batch, hidden_dim)
            attention_weights: Normalised weights,  shape (batch, seq_len)
        """
        # Raw attention scores: (batch, seq_len, 1) → squeeze → (batch, seq_len)
        scores = self.attention_linear(hidden_states).squeeze(-1)

        # Apply padding mask: set padded positions to -inf before softmax
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)   # (batch, seq_len)

        # Weighted sum: (batch, 1, seq_len) × (batch, seq_len, hidden_dim)
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch, 1, seq_len)
            hidden_states,                   # (batch, seq_len, hidden_dim)
        ).squeeze(1)                         # (batch, hidden_dim)

        return context, attention_weights


# =============================================================================
# LSTM RUL MODEL
# =============================================================================

class LSTMRULModel(nn.Module if TORCH_AVAILABLE else object):
    """
    Bidirectional LSTM with temporal attention for RUL regression.

    Full forward pass:
        1. Input projection: linear(input_size → hidden_size)
        2. Bidirectional LSTM: (seq_len, hidden_size) → (seq_len, 2*hidden_size)
        3. Layer normalisation over hidden states
        4. Temporal attention: (seq_len, 2*hidden_size) → (2*hidden_size,)
        5. RUL regression head: dense(2H → H → 1) → rul ∈ [0, 1]
        6. Failure classification head: dense(2H → 1) → fail_prob ∈ [0, 1]

    Args:
        input_size    : Number of features per timestep (N_FEATURES = 15)
        hidden_size   : LSTM hidden dimension. Default 128
        num_layers    : Number of stacked LSTM layers. Default 2
        dropout       : Dropout probability. Default 0.3
        bidirectional : Use bidirectional LSTM. Default True
    """

    def __init__(
        self,
        input_size:    int   = N_FEATURES,
        hidden_size:   int   = HIDDEN_SIZE,
        num_layers:    int   = NUM_LAYERS,
        dropout:       float = DROPOUT,
        bidirectional: bool  = BIDIRECTIONAL,
    ) -> None:
        super().__init__()

        self.input_size    = input_size
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.directions    = 2 if bidirectional else 1
        self.lstm_out_dim  = hidden_size * self.directions

        # --- Input projection: project raw features to hidden space ---
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        # --- Bidirectional LSTM ---
        self.lstm = nn.LSTM(
            input_size    = hidden_size,        # after projection
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,              # (batch, seq, features)
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
        )

        # --- Layer normalisation over LSTM output ---
        self.layer_norm = nn.LayerNorm(self.lstm_out_dim)

        # --- Temporal attention ---
        self.attention = TemporalAttention(self.lstm_out_dim)

        # --- RUL regression head ---
        # Output is normalised RUL ∈ [0, 1]; scale by max_rul in engine layer
        self.rul_head = nn.Sequential(
            nn.Linear(self.lstm_out_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid(),   # normalised output ∈ [0, 1]
        )

        # --- Binary failure classification head (auxiliary) ---
        # Feeds the CostSensitiveBCELoss during training
        self.failure_head = nn.Sequential(
            nn.Linear(self.lstm_out_dim, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            # No sigmoid here — use BCEWithLogitsLoss for numerical stability
        )

        # Weight initialisation
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Xavier uniform for linear layers, orthogonal for LSTM weights.
        Proper initialisation reduces the vanishing gradient problem.
        """
        for name, param in self.named_parameters():
            if "lstm" in name:
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param.data)
                elif "bias" in name:
                    # Set forget gate bias to 1 — helps retain long-term memory
                    n = param.size(0)
                    param.data.fill_(0)
                    param.data[n // 4 : n // 2] = 1.0
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

    def forward(
        self,
        x:    torch.Tensor,                   # (batch, seq_len, input_size)
        mask: Optional[torch.Tensor] = None,  # (batch, seq_len) padding mask
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x    : Feature tensor, shape (batch, seq_len, input_size)
            mask : Optional padding mask for variable-length sequences

        Returns:
            rul_pred          : Normalised RUL ∈ [0, 1], shape (batch, 1)
            fail_logit        : Raw failure logit (pre-sigmoid), shape (batch, 1)
            attention_weights : Attention over timesteps, shape (batch, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # 1. Input projection
        x_proj = self.input_proj(x)   # (batch, seq_len, hidden_size)

        # 2. LSTM
        lstm_out, _ = self.lstm(x_proj)   # (batch, seq_len, lstm_out_dim)

        # 3. Layer normalisation
        lstm_out = self.layer_norm(lstm_out)

        # 4. Temporal attention
        context, attn_weights = self.attention(lstm_out, mask=mask)
        # context: (batch, lstm_out_dim)

        # 5. RUL prediction
        rul_pred = self.rul_head(context)         # (batch, 1)

        # 6. Failure classification (auxiliary)
        fail_logit = self.failure_head(context)   # (batch, 1) — raw logit

        return rul_pred, fail_logit, attn_weights

    def predict_rul_hours(
        self,
        x:       torch.Tensor,
        max_rul: float = 8760.0,
    ) -> float:
        """
        Convenience method for single-device inference.

        Args:
            x       : Feature tensor, shape (1, seq_len, input_size)
            max_rul : De-normalisation constant (max RUL in hours)

        Returns:
            float: Predicted RUL in hours
        """
        self.eval()
        with torch.no_grad():
            rul_norm, _, _ = self(x)
            return float(rul_norm.item() * max_rul)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str) -> None:
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "config": {
                "input_size":    self.input_size,
                "hidden_size":   self.hidden_size,
                "num_layers":    self.num_layers,
                "bidirectional": self.bidirectional,
            },
        }, path)
        logger.info("LSTM checkpoint saved → %s", path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "LSTMRULModel":
        """Load model from checkpoint."""
        ckpt   = torch.load(path, map_location=device)
        config = ckpt["config"]
        model  = cls(**config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        logger.info("LSTM checkpoint loaded ← %s (%d params)",
                    path, model.count_parameters())
        return model
