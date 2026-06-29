"""
Model + training hyperparameters for the StarEmbed auto-research pipeline.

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

Auto-research agents may modify this file freely as long as the contract holds.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# --- Hyperparameters ---
BATCH_SIZE: int = 256
NUM_EPOCHS: int = 500
LEARNING_RATE: float = 8e-4
WEIGHT_DECAY: float = 1e-4
EARLY_STOP_PATIENCE: int = 40
EARLY_STOP_MIN_DELTA: float = 5e-5
MAX_TRAIN_SECONDS: int = 5 * 60 * 60

# --- Model-specific knobs ---
HIDDEN_DIM: int = 192
NUM_LAYERS: int = 1
BIDIRECTIONAL: bool = True
DROPOUT: float = 0.1
TOPK_POOL_K: int = 8


class ResidualDepthwiseSeparableConvBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dilation: int,
        kernel_size: int = 5,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=hidden_dim,
        )
        self.pointwise = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        valid = ~padding_mask
        masked_x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        out = masked_x.transpose(1, 2)
        out = self.depthwise(out)
        out = self.pointwise(out)
        out = out.transpose(1, 2)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.norm(masked_x + out)
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)


class PMAPooling(nn.Module):
    def __init__(self, dim: int, num_seeds: int = 2, num_heads: int = 4):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(num_seeds, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        seeds = self.seeds.unsqueeze(0).expand(x.size(0), -1, -1)
        out, _ = self.attn(seeds, x, x, key_padding_mask=~valid)
        return self.norm(out).flatten(1)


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

        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.tcn = nn.ModuleList(
            ResidualDepthwiseSeparableConvBlock(
                hidden_dim=hidden_dim,
                dilation=dilation,
                kernel_size=5,
                dropout=dropout,
            )
            for dilation in (1, 2, 4, 8)
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pma = PMAPooling(out_dim, num_seeds=2, num_heads=4)
        pooled_dim = out_dim * 5 + input_dim * 3
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        input_valid = ~padding_mask
        raw_mean = (x * input_valid.unsqueeze(-1)).sum(1)
        raw_mean = raw_mean / input_valid.sum(1, keepdim=True).clamp(min=1)
        raw_max = x.masked_fill(~input_valid.unsqueeze(-1), float("-inf")).amax(1)
        raw_max = torch.where(torch.isfinite(raw_max), raw_max, torch.zeros_like(raw_max))
        raw_centered = (x - raw_mean.unsqueeze(1)).masked_fill(~input_valid.unsqueeze(-1), 0.0)
        raw_var = raw_centered.square().sum(1) / input_valid.sum(1, keepdim=True).clamp(min=1)
        raw_std = torch.sqrt(raw_var.clamp_min(0.0) + 1e-6)

        out = self.input_proj(self.input_norm(x))
        out = out.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        for block in self.tcn:
            out = block(out, padding_mask)

        lengths = (~padding_mask).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            out, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        valid = ~padding_mask[:, : out.size(1)]
        mean_out = (out * valid.unsqueeze(-1)).sum(1)
        mean_out = mean_out / valid.sum(1, keepdim=True).clamp(min=1)
        pma_out = self.pma(out, valid)
        centered = (out - mean_out.unsqueeze(1)).masked_fill(~valid.unsqueeze(-1), 0.0)
        var_out = centered.square().sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        std_out = torch.sqrt(var_out.clamp_min(0.0) + 1e-6)
        if self.bidirectional:
            final_out = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            final_out = h_n[-1]
        out = torch.cat([mean_out, std_out, final_out, pma_out, raw_mean, raw_max, raw_std], dim=1)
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
    tempered_weights = torch.sqrt(class_weights)
    tempered_weights = tempered_weights / tempered_weights.mean()
    return nn.CrossEntropyLoss(weight=tempered_weights)
