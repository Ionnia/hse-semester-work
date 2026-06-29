"""
Fixed training/evaluation harness for the StarEmbed auto-research pipeline.

Auto-research agents must NOT edit this file. They are restricted to
`feature_engineering.py` and `model.py`. This module:

  * loads the StarEmbed parquet splits,
  * calls `feature_engineering.build_dataset` to produce padded tensors,
  * builds model/optimizer/criterion via `model.py`,
  * runs the train loop with a 45-minute wall-clock cap and val-loss early
    stopping, restoring the best-val checkpoint before final evaluation,
  * computes Accuracy / Balanced Accuracy / Macro F1 / Weighted F1 /
    ROC AUC (micro & macro) on val and test,
  * returns and prints a JSON-serialisable result dict for the agent to parse.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import feature_engineering as fe
import model as M


DEFAULT_BASE_PATH = "/kaggle/input/datasets/ionnia/starembed"


class _LightCurveDataset(Dataset):
    def __init__(self, sequences: np.ndarray, padding_mask: np.ndarray, labels: np.ndarray):
        self.sequences = torch.as_tensor(sequences, dtype=torch.float32)
        self.padding_mask = torch.as_tensor(padding_mask, dtype=torch.bool)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.sequences[i], self.padding_mask[i], self.labels[i]


def _load_splits(base_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = Path(base_path)
    train_df = pd.read_parquet(base / "StarEmbed_final_train.parquet")
    val_df = pd.read_parquet(base / "StarEmbed_final_val.parquet")
    test_df = pd.read_parquet(base / "StarEmbed_final_test.parquet")
    return train_df, val_df, test_df


def _make_loader(prepared: dict, batch_size: int, shuffle: bool) -> DataLoader:
    ds = _LightCurveDataset(
        prepared["sequences"], prepared["padding_mask"], prepared["labels"]
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def _compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes)
    weights = len(labels) / (num_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def _train_epoch(model, loader, criterion, optimizer, device, epoch: int, num_epochs: int) -> float:
    model.train()
    total, n = 0.0, 0
    for seqs, masks, lbls in loader:
        seqs = seqs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(seqs, masks)
        loss = criterion(logits, lbls)
        loss.backward()
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def _eval_loss(model, loader, criterion, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for seqs, masks, lbls in loader:
        seqs = seqs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)
        total += criterion(model(seqs, masks), lbls).item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def _predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for seqs, masks, lbls in loader:
        seqs = seqs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(seqs, masks)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_labels.append(lbls.numpy())
        all_preds.append(preds)
        all_probs.append(probs)
    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def _compute_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray, num_classes: int) -> dict:
    y_bin = label_binarize(labels, classes=np.arange(num_classes))
    if num_classes == 2 and y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    per_class_auc = []
    for k in range(num_classes):
        col = y_bin[:, k]
        if 0 < col.sum() < len(col) and len(np.unique(probs[:, k])) > 1:
            per_class_auc.append(roc_auc_score(col, probs[:, k]))
        else:
            per_class_auc.append(np.nan)
    per_class_auc = np.asarray(per_class_auc)

    try:
        roc_micro = roc_auc_score(y_bin, probs, average="micro", multi_class="ovr")
    except ValueError:
        roc_micro = float("nan")

    return {
        "Accuracy": float(accuracy_score(labels, preds)),
        "Balanced Accuracy": float(balanced_accuracy_score(labels, preds)),
        "Macro F1": float(f1_score(labels, preds, average="macro")),
        "Weighted F1": float(f1_score(labels, preds, average="weighted")),
        "ROC AUC (micro)": float(roc_micro),
        "ROC AUC (macro)": float(np.nanmean(per_class_auc)),
    }


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def run(
    base_path: str = DEFAULT_BASE_PATH,
    device: str | torch.device | None = None,
    max_train_seconds: int | None = None,
    num_epochs: int | None = None,
) -> dict:
    """Run the full pipeline and return a result dict.

    The optional `max_train_seconds` / `num_epochs` arguments override the
    values from `model.py` — useful for local smoke tests. In production
    (Kaggle) leave them as None so the contract values apply.
    """
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(device)

    max_train_seconds = max_train_seconds if max_train_seconds is not None else M.MAX_TRAIN_SECONDS
    num_epochs = num_epochs if num_epochs is not None else M.NUM_EPOCHS

    print(f"[train] device={device} | max_train_seconds={max_train_seconds} | num_epochs={num_epochs}")

    # 1. Data
    train_df, val_df, test_df = _load_splits(base_path)
    train_prep = fe.build_dataset(train_df)
    class_to_target = train_prep["class_to_target"]
    val_prep = fe.build_dataset(val_df, class_to_target=class_to_target)
    test_prep = fe.build_dataset(test_df, class_to_target=class_to_target)

    num_classes = len(class_to_target)
    input_dim = len(train_prep["feature_cols"])
    print(f"[train] num_classes={num_classes} input_dim={input_dim} "
          f"train={len(train_prep['labels'])} val={len(val_prep['labels'])} test={len(test_prep['labels'])}")

    train_loader = _make_loader(train_prep, M.BATCH_SIZE, shuffle=True)
    val_loader = _make_loader(val_prep, M.BATCH_SIZE, shuffle=False)
    test_loader = _make_loader(test_prep, M.BATCH_SIZE, shuffle=False)

    # 2. Model / optim / loss
    class_weights = _compute_class_weights(train_prep["labels"], num_classes).to(device)
    model = M.build_model(input_dim=input_dim, num_classes=num_classes).to(device)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print(f"[train] DataParallel over {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    optimizer = M.build_optimizer(model)
    criterion = M.build_criterion(class_weights).to(device)

    # 3. Train loop
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    bad_epochs = 0
    best_state: dict | None = None
    stopped_reason = "max_epochs"
    epochs_completed = 0

    t0 = time.monotonic()
    for epoch in range(1, num_epochs + 1):
        train_loss = _train_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs)
        val_loss = _eval_loss(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        epochs_completed = epoch
        elapsed = time.monotonic() - t0
        print(f"[train] epoch {epoch:02d}/{num_epochs} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | elapsed={elapsed:.1f}s")

        if best_val - val_loss > M.EARLY_STOP_MIN_DELTA:
            best_val = val_loss
            bad_epochs = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in _unwrap(model).state_dict().items()
            }
        else:
            bad_epochs += 1

        if bad_epochs >= M.EARLY_STOP_PATIENCE:
            stopped_reason = "early_stop"
            break
        if elapsed >= max_train_seconds:
            stopped_reason = "time_budget"
            break

    train_seconds = time.monotonic() - t0
    if best_state is not None:
        _unwrap(model).load_state_dict(best_state)
        print(f"[train] restored best checkpoint (val_loss={best_val:.4f})")

    # 4. Final evaluation
    val_labels, val_preds, val_probs = _predict(model, val_loader, device)
    test_labels, test_preds, test_probs = _predict(model, test_loader, device)
    metrics_val = _compute_metrics(val_labels, val_preds, val_probs, num_classes)
    metrics_test = _compute_metrics(test_labels, test_preds, test_probs, num_classes)

    result = {
        "metrics_val": metrics_val,
        "metrics_test": metrics_test,
        "epochs_completed": epochs_completed,
        "train_seconds": train_seconds,
        "stopped_reason": stopped_reason,
        "best_val_loss": best_val if best_state is not None else None,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "num_classes": num_classes,
        "input_dim": input_dim,
    }

    print("[train] RESULT_JSON " + json.dumps(result))
    return result


if __name__ == "__main__":
    run()
