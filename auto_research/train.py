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
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import feature_engineering as fe
import model as M


DEFAULT_BASE_PATH = "/kaggle/input/datasets/ionnia/starembed"

# Number of test-time-augmentation windows per object at FINAL evaluation.
# Each object is scored on up to K deterministic, evenly-spaced 512-windows
# spanning its full lightcurve; the K softmax-prob vectors are averaged before
# argmax. Tunable. K=1 reproduces the legacy first-512 single-window eval.
TTA_WINDOWS: int = 8

# Phase-sort experiment: after a 512-event window is selected, reorder its
# VALID (non-pad) events by ascending folded phase so the folded light curve
# becomes contiguous and the TCN's local convolutions see the discriminative
# folded morphology (eclipse dips, RR-Lyrae sawtooth) directly. Applied to
# BOTH the train Dataset window AND every TTA window so train/eval match.
# Toggle to False to revert to MJD-ordered windows.
PHASE_SORT: bool = True

# Feature-column indices into the [.., 15] event feature vectors (see
# feature_engineering.FEATURE_COLS). Only these few are touched by phase-sort.
_IDX_MJD_DELTA_LOG = 0   # repurposed -> folded-phase position ph in [0,1)
_IDX_DT_PREV_LOG = 1     # repurposed -> log1p(folded-phase sampling gap)
_IDX_PHASE_SIN = 13      # sin(2*pi*phase)
_IDX_PHASE_COS = 14      # cos(2*pi*phase)


def _phase_sort_window(out: np.ndarray, n_valid: int) -> None:
    """In-place phase-sort the first `n_valid` rows of a [pad_len, F] window.

    Reorders ONLY the valid (non-pad) leading rows by ascending recovered
    folded phase, then recomputes the two order-dependent feature columns in
    phase order:
      * index 0 (mjd_delta_log)  -> the folded-phase position ph in [0,1);
      * index 1 (dt_prev_log)    -> log1p(phase_gap), the sorted folded-curve
        sampling gap (gap[0] = ph[0]; gap[i] = ph[i] - ph[i-1] >= 0).
    All other columns are the original per-event values, merely reordered. Pad
    rows (index >= n_valid) are left untouched (exactly zero). No-op when
    PHASE_SORT is False or n_valid <= 1.
    """
    if not PHASE_SORT or n_valid <= 1:
        return
    valid = out[:n_valid]
    # Recover folded phase in [0,1) from sin/cos of 2*pi*phase.
    phase = np.arctan2(valid[:, _IDX_PHASE_SIN], valid[:, _IDX_PHASE_COS])
    ph = np.mod(phase / (2.0 * np.pi), 1.0).astype(np.float32)
    order = np.argsort(ph, kind="stable")
    sorted_rows = valid[order]
    ph_sorted = ph[order]
    # Recompute order-dependent features in phase order.
    phase_gap = np.empty_like(ph_sorted)
    phase_gap[0] = ph_sorted[0]
    phase_gap[1:] = ph_sorted[1:] - ph_sorted[:-1]
    sorted_rows[:, _IDX_MJD_DELTA_LOG] = ph_sorted
    sorted_rows[:, _IDX_DT_PREV_LOG] = np.log1p(phase_gap)
    out[:n_valid] = sorted_rows


class _LightCurveDataset(Dataset):
    def __init__(self, sequences: np.ndarray, padding_mask: np.ndarray, labels: np.ndarray):
        self.sequences = torch.as_tensor(sequences, dtype=torch.float32)
        self.padding_mask = torch.as_tensor(padding_mask, dtype=torch.bool)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.sequences[i], self.padding_mask[i], self.labels[i]


class _WindowedLightCurveDataset(Dataset):
    """Windows each object's full (untruncated) event sequence to `pad_len`.

    For objects with more than `pad_len` events:
      * if `augment` is True (train), pick a FRESH random contiguous window each
        __getitem__ call, so the model sees the whole lightcurve over epochs;
      * otherwise (val/test), take the deterministic first `pad_len` events,
        which reproduces the legacy first-512 behaviour exactly.

    For objects with at most `pad_len` events, the sequence is front-loaded into
    a zero-padded buffer with the padded tail masked True (PAD).
    """

    def __init__(
        self,
        event_sequences: list,
        event_lengths: np.ndarray,
        labels: np.ndarray,
        pad_len: int = fe.PAD_LENGTH,
        augment: bool = False,
    ):
        self.event_sequences = event_sequences
        self.event_lengths = np.asarray(event_lengths, dtype=np.int64)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.pad_len = int(pad_len)
        self.augment = bool(augment)
        self.n_features = (
            event_sequences[0].shape[1] if len(event_sequences) else 0
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        seq = self.event_sequences[i]
        n_i = int(self.event_lengths[i])
        pad_len = self.pad_len

        out = np.zeros((pad_len, self.n_features), dtype=np.float32)
        mask = np.ones(pad_len, dtype=np.bool_)  # True == PAD

        if n_i <= pad_len:
            out[:n_i] = seq[:n_i]
            mask[:n_i] = False
            n_valid = n_i
        else:
            if self.augment:
                start = random.randint(0, n_i - pad_len)
            else:
                start = 0
            out[:] = seq[start:start + pad_len]
            mask[:] = False
            n_valid = pad_len

        # Phase-sort the valid events into a contiguous folded light curve
        # (no-op when PHASE_SORT is False). Pads stay zero at the tail.
        _phase_sort_window(out, n_valid)

        return (
            torch.from_numpy(out),
            torch.from_numpy(mask),
            self.labels[i],
        )


def _load_splits(base_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = Path(base_path)
    train_df = pd.read_parquet(base / "StarEmbed_final_train.parquet")
    val_df = pd.read_parquet(base / "StarEmbed_final_val.parquet")
    test_df = pd.read_parquet(base / "StarEmbed_final_test.parquet")
    return train_df, val_df, test_df


def _make_loader(
    prepared: dict, batch_size: int, shuffle: bool, augment: bool = False
) -> DataLoader:
    ds = _WindowedLightCurveDataset(
        prepared["event_sequences"],
        prepared["event_lengths"],
        prepared["labels"],
        pad_len=fe.PAD_LENGTH,
        augment=augment,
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


def _tta_window_starts(n_i: int, pad_len: int, k: int) -> np.ndarray:
    """Deterministic start positions for an object's TTA windows.

    * n_i <= pad_len  -> single window starting at 0 (K_eff = 1); the caller
      front-loads and pads it, reproducing the first-512 padded form exactly.
    * n_i  > pad_len  -> up to `k` evenly-spaced starts spanning the closed
      interval [0, n_i - pad_len], de-duplicated (so K_eff <= k). Each window
      is a full, unpadded [pad_len, F] slice.
    """
    if n_i <= pad_len:
        return np.zeros(1, dtype=np.int64)
    starts = np.linspace(0, n_i - pad_len, num=max(1, k)).round().astype(np.int64)
    return np.unique(starts)


@torch.no_grad()
def _tta_predict(
    model,
    event_sequences: list,
    event_lengths: np.ndarray,
    labels: np.ndarray,
    device,
    num_classes: int,
    pad_len: int = fe.PAD_LENGTH,
    k: int = TTA_WINDOWS,
    batch_size: int = M.BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test-time-augmentation predictor.

    For each object i, generate up to `k` deterministic windows (see
    `_tta_window_starts`), forward all windows through the model in chunks of
    `batch_size` (windows flattened across objects to bound GPU memory),
    softmax each, then AVERAGE the per-object softmax-prob vectors. Returns
    (labels, preds=argmax(avg prob), probs=avg prob[num_objects, num_classes]).
    Fully deterministic вЂ” no randomness at eval. Training is untouched.
    """
    model.eval()
    labels = np.asarray(labels)
    event_lengths = np.asarray(event_lengths, dtype=np.int64)
    n_obj = len(labels)
    n_features = event_sequences[0].shape[1] if n_obj else 0

    # Flatten every window of every object into a flat list, remembering which
    # object each window belongs to so we can scatter-average the probs back.
    flat_seqs: list[np.ndarray] = []
    flat_masks: list[np.ndarray] = []
    owner: list[int] = []
    for i in range(n_obj):
        seq = event_sequences[i]
        n_i = int(event_lengths[i])
        starts = _tta_window_starts(n_i, pad_len, k)
        for start in starts.tolist():
            out = np.zeros((pad_len, n_features), dtype=np.float32)
            mask = np.ones(pad_len, dtype=np.bool_)  # True == PAD
            if n_i <= pad_len:
                out[:n_i] = seq[:n_i]
                mask[:n_i] = False
                n_valid = n_i
            else:
                out[:] = seq[start:start + pad_len]
                mask[:] = False
                n_valid = pad_len
            # Phase-sort each TTA window identically to the train Dataset path.
            _phase_sort_window(out, n_valid)
            flat_seqs.append(out)
            flat_masks.append(mask)
            owner.append(i)

    sum_probs = np.zeros((n_obj, num_classes), dtype=np.float64)
    win_counts = np.zeros(n_obj, dtype=np.int64)
    owner_arr = np.asarray(owner, dtype=np.int64)

    # Forward windows in model-batch chunks of `batch_size`.
    n_windows = len(flat_seqs)
    for b in range(0, n_windows, batch_size):
        seqs = torch.from_numpy(np.stack(flat_seqs[b:b + batch_size])).to(device, non_blocking=True)
        masks = torch.from_numpy(np.stack(flat_masks[b:b + batch_size])).to(device, non_blocking=True)
        logits = model(seqs, masks)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        idx = owner_arr[b:b + batch_size]
        np.add.at(sum_probs, idx, probs)
        np.add.at(win_counts, idx, 1)

    avg_probs = (sum_probs / np.maximum(win_counts, 1)[:, None]).astype(np.float32)
    preds = avg_probs.argmax(axis=1).astype(np.int64)
    return labels.astype(np.int64), preds, avg_probs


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


def _print_h0_diagnostics(
    split: str,
    labels: np.ndarray,
    preds: np.ndarray,
    num_classes: int,
    class_names: list,
) -> None:
    """Print confusion matrix + per-class precision/recall/F1/support.

    Training-neutral: consumes the already-computed labels/preds and only
    prints. Rows = true target, cols = pred target, ordered 0..C-1. Lines are
    prefixed `[H0] {split} ...` for greppability.
    """
    target_idx = np.arange(num_classes)
    cm = confusion_matrix(labels, preds, labels=target_idx)
    prec, rec, f1, support = precision_recall_fscore_support(
        labels, preds, labels=target_idx, average=None, zero_division=0
    )
    print(f"[H0] {split} confusion (rows=true, cols=pred; order={list(class_names)})")
    for t in range(num_classes):
        print(f"[H0] {split} confusion {class_names[t]}: {cm[t].tolist()}")
    print(f"[H0] {split} per-class (name: precision recall f1 support)")
    for t in range(num_classes):
        print(f"[H0] {split} per-class {class_names[t]}: "
              f"{prec[t]:.4f} {rec[t]:.4f} {f1[t]:.4f} {int(support[t])}")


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
    values from `model.py` вЂ” useful for local smoke tests. In production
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

    train_loader = _make_loader(train_prep, M.BATCH_SIZE, shuffle=True, augment=True)
    val_loader = _make_loader(val_prep, M.BATCH_SIZE, shuffle=False, augment=False)
    test_loader = _make_loader(test_prep, M.BATCH_SIZE, shuffle=False, augment=False)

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

    # 4. Final evaluation (TTA: average softmax over up to TTA_WINDOWS
    #    deterministic windows per object). Early-stop val_loss above is
    #    UNCHANGED (deterministic first-512 single window via val_loader), so
    #    the training trajectory and checkpoint selection match baseline.
    val_labels, val_preds, val_probs = _tta_predict(
        model, val_prep["event_sequences"], val_prep["event_lengths"],
        val_prep["labels"], device, num_classes,
        pad_len=fe.PAD_LENGTH, k=TTA_WINDOWS, batch_size=M.BATCH_SIZE,
    )
    test_labels, test_preds, test_probs = _tta_predict(
        model, test_prep["event_sequences"], test_prep["event_lengths"],
        test_prep["labels"], device, num_classes,
        pad_len=fe.PAD_LENGTH, k=TTA_WINDOWS, batch_size=M.BATCH_SIZE,
    )
    metrics_val = _compute_metrics(val_labels, val_preds, val_probs, num_classes)
    metrics_test = _compute_metrics(test_labels, test_preds, test_probs, num_classes)

    # H0 diagnostics (additive, training-neutral): confusion matrices and
    # per-class precision/recall/F1/support on val and test, plus raw probs
    # saved for offline H1. target_to_class maps target idx -> object_class id.
    target_to_class = {int(t): int(c) for c, t in class_to_target.items()}
    class_names = [target_to_class[t] for t in range(num_classes)]
    _print_h0_diagnostics("val", val_labels, val_preds, num_classes, class_names)
    _print_h0_diagnostics("test", test_labels, test_preds, num_classes, class_names)
    np.savez(
        "/kaggle/working/probs.npz",
        val_probs=val_probs,
        val_labels=val_labels,
        test_probs=test_probs,
        test_labels=test_labels,
        target_to_class=np.array(class_names),
    )
    print("[H0] saved /kaggle/working/probs.npz "
          f"(val_probs={val_probs.shape} test_probs={test_probs.shape})")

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
