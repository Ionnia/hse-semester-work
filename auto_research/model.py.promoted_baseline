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

import math

import torch
import torch.nn as nn

# --- Hyperparameters ---
BATCH_SIZE: int = 256
NUM_EPOCHS: int = 500
LEARNING_RATE: float = 8e-4
WEIGHT_DECAY: float = 1e-4
EARLY_STOP_PATIENCE: int = 15
EARLY_STOP_MIN_DELTA: float = 5e-5
MAX_TRAIN_SECONDS: int = 5 * 60 * 60
LR_WARMUP_STEPS: int = 1        # iter4 probe: no warmup
LR_TOTAL_STEPS: int = 11400     # unused when min_factor=1.0 (scale is constant 1.0)
LR_MIN_FACTOR: float = 1.0      # 1.0 => constant LR (isolates patience vs schedule)
LOGIT_ADJUST_TAU: float = 0.65

# --- Model-specific knobs ---
HIDDEN_DIM: int = 256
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


class LogitAdjustedCE(nn.Module):
    """Menon et al. 2020 logit adjustment: add tau*log(prior) to logits inside the
    loss, with UNWEIGHTED CE. Corrects the imbalanced decision boundary without the
    per-example gradient rescaling that plain class-reweighting does."""
    def __init__(self, class_weights: torch.Tensor, tau: float = LOGIT_ADJUST_TAU):
        super().__init__()
        prior = 1.0 / class_weights.clamp_min(1e-12)
        prior = prior / prior.sum()
        self.register_buffer("adjust", tau * torch.log(prior.clamp_min(1e-12)))
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.ce(logits + self.adjust.to(logits.dtype), labels)


def build_model(input_dim: int, num_classes: int) -> nn.Module:
    return LSTMClassifier(input_dim=input_dim, num_classes=num_classes)


class WarmupCosineAdamW(torch.optim.AdamW):
    """AdamW that schedules its own LR: linear warmup then cosine decay to a floor.

    train.py calls .step() once per batch and never steps a scheduler, so the
    schedule must live inside the optimizer.
    """
    def __init__(self, params, lr, weight_decay, warmup_steps, total_steps, min_factor):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self._base_lr = lr
        self._warmup = max(1, warmup_steps)
        self._total = max(self._warmup + 1, total_steps)
        self._min_factor = min_factor
        self._step_num = 0

    def _lr_scale(self) -> float:
        t = self._step_num
        if t < self._warmup:
            return (t + 1) / self._warmup
        progress = (t - self._warmup) / (self._total - self._warmup)
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self._min_factor + (1.0 - self._min_factor) * cosine

    def step(self, closure=None):
        scale = self._lr_scale()
        for group in self.param_groups:
            group["lr"] = self._base_lr * scale
        self._step_num += 1
        return super().step(closure)


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return WarmupCosineAdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=LR_WARMUP_STEPS,
        total_steps=LR_TOTAL_STEPS,
        min_factor=LR_MIN_FACTOR,
    )


def build_criterion(class_weights: torch.Tensor) -> nn.Module:
    return LogitAdjustedCE(class_weights)
