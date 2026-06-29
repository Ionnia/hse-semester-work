"""
Model + training hyperparameters for the StarEmbed LSTM auto-research pipeline.

>>> THIS IS THE ONLY FILE THE AGENT MAY EDIT <<<
Goal: get the best possible metrics from an **LSTM** classifier on the four
fixed input features (see feature_engineering.py). See AUTORESEARCH.md for the
full rules. In short, you may freely change everything in this file PROVIDED
the model stays, at its core, an `nn.LSTM` sequence encoder feeding a
classification head:

  * Architecture (must keep the LSTM core): hidden size, number of stacked
    layers (depth), bidirectionality, dropout, layer norm, residual stacking,
    an optional linear input projection, the pooling strategy over LSTM
    outputs, and the MLP classification head.
  * Training loop (exposed here; train.py consumes these and is frozen):
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, EARLY_STOP_PATIENCE,
    EARLY_STOP_MIN_DELTA, MAX_TRAIN_SECONDS, the optimizer (build_optimizer),
    and the loss (build_criterion). LR schedules must self-step inside the
    optimizer (train.py calls optimizer.step() per batch and steps no scheduler).

  * DO NOT replace the LSTM with a Transformer / attention-only / TCN / CNN /
    MLP sequence encoder. Attention may appear only as a pooling layer in the
    head, never as the primary temporal model.

Public contract (the training harness imports these symbols and nothing else):

    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, MAX_TRAIN_SECONDS

    build_model(input_dim: int, num_classes: int) -> nn.Module
        forward signature: logits = model(sequences, padding_mask)
            sequences   : FloatTensor [B, T, input_dim]
            padding_mask: BoolTensor  [B, T]            True at PAD positions
            logits      : FloatTensor [B, num_classes]  raw (pre-softmax)

    build_optimizer(model) -> torch.optim.Optimizer
    build_criterion(class_weights: torch.Tensor) -> nn.Module
        called as criterion(logits, labels) and returns a scalar loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# --- Hyperparameters (training loop knobs; tune freely) ---
BATCH_SIZE: int = 2048
NUM_EPOCHS: int = 50
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
EARLY_STOP_PATIENCE: int = 8
EARLY_STOP_MIN_DELTA: float = 1e-4
MAX_TRAIN_SECONDS: int = 45 * 60      # keep <= 45 * 60 = 2700

# --- Model-specific knobs (tune freely; keep the LSTM core) ---
HIDDEN_DIM: int = 256
NUM_LAYERS: int = 1
BIDIRECTIONAL: bool = False
DROPOUT: float = 0.1


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        bidirectional: bool = BIDIRECTIONAL,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        out_dim = hidden_dim * (2 if bidirectional else 1)

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        out = self.input_proj(x)

        lengths = (~padding_mask).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            out, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        valid = ~padding_mask[:, : out.size(1)]
        out = (out * valid.unsqueeze(-1)).sum(1)
        out = out / valid.sum(1, keepdim=True).clamp(min=1)

        return self.head(out)


def build_model(input_dim: int, num_classes: int) -> nn.Module:
    return LSTMClassifier(input_dim=input_dim, num_classes=num_classes)


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def build_criterion(class_weights: torch.Tensor) -> nn.Module:
    return nn.CrossEntropyLoss(weight=class_weights)
