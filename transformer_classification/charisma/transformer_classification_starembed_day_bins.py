# %% [markdown]
# # StarEmbed Transformer — аугментация "day_bins"
#
# - Сравнение стратегий аугментации длинных (> 512 наблюдений) кривых блеска StarEmbed.
# - Эта версия: STRATEGY = "day_bins" — на train для длинных кривых каждую эпоху случайно
#   выбираются дни-бины целиком, точки копятся до MAX_LENGTH, итог сортируется по времени.
# - val/test всегда детерминированно используют первые MAX_LENGTH наблюдений (как и во всех стратегиях).
# - Эксперименты 1-7 при длине 512; адаптировано из transformer_classification_starembed_multi_basic.

# %%
#!/usr/bin/env python
# coding: utf-8
"""
Transformer-классификация астрономических объектов по кривым блеска StarEmbed —
эксперимент сравнения стратегий аугментации длинных кривых (> MAX_LENGTH наблюдений).

STRATEGY = "day_bins": для длинных кривых на train каждую эпоху случайно выбираются дни-бины
целиком, точки копятся до MAX_LENGTH (излишки последнего бина выкидываются), итог сортируется
по времени. val/test детерминированно используют первые MAX_LENGTH точек (одинаково для всех
стратегий).

Адаптировано из transformer_classification_starembed_multi_basic.py: в отличие от базового
скрипта, кривые НЕ обрезаются на этапе препроцессинга — LightCurveDataset хранит их полной
длины и обрезает/паддит/аугментирует уже в __getitem__ (как в LSTM-скрипте). Модели, цикл
обучения, оценка, сохранение и графики оставлены без изменений. Запускаются эксперименты 1-7
при длине последовательности 512.

Запуск локально:   python transformer_classification_starembed_day_bins.py
Запуск на кластере: sbatch transformer_classification_starembed_day_bins.sbatch
"""

import os
import sys
import json
import time
import gc
import math

import matplotlib
matplotlib.use("Agg")  # batch-режим: без дисплея, только savefig

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize
from joblib import Parallel, delayed


# %%
# ====================================================================================
# Конфигурация (переопределяется через переменные окружения в .sbatch)
# ====================================================================================
# Каталог с parquet-файлами StarEmbed. На кластере по умолчанию ~/datasets/StarEmbed.
DATA_DIR = os.path.expanduser(os.environ.get("DATA_DIR", "~/datasets/StarEmbed"))
# Куда складывать результаты (графики, метрики, история лоссов).
OUTPUT_DIR = os.path.expanduser(os.environ.get("OUTPUT_DIR", "./transformer_results"))

train_path = os.path.join(DATA_DIR, "StarEmbed_final_train.parquet")
test_path  = os.path.join(DATA_DIR, "StarEmbed_final_test.parquet")
val_path   = os.path.join(DATA_DIR, "StarEmbed_final_val.parquet")

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- global experiment config ---
MAX_LENGTH = 512                                          # длина последовательности (обрезка / padding)
STRATEGY = "day_bins"   # один из: "random_subset", "random_window", "day_bins"
EXPANSION_FACTOR = int(os.environ.get("EXPANSION_FACTOR", 1))  # во сколько сэмплов разворачивать длинную кривую (аугментация)
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", 100))      # верхняя граница; ранняя остановка обычно срабатывает раньше
PATIENCE = int(os.environ.get("PATIENCE", 20))           # эпох без улучшения val-loss до остановки
MIN_DELTA = 1e-4                                          # минимальное улучшение, считающееся значимым

# Препроцессинг
ALL_FEATURE_COLS = ("mjd_delta", "lgwave", "flux_scaled", "flux_err_scaled", "flux_mean_log", "flux_std_log")
N_JOBS = int(os.environ.get("N_JOBS", 4))
PREPROCESS_CHUNK_SIZE = 2048
BATCH_SIZE_OVERRIDE = None  # ручная фиксация батча; None → авто по длине (см. ниже)


def parallelize_if_multigpu(model):
    """Обернуть модель в nn.DataParallel при нескольких доступных CUDA-устройствах.

    На одном GPU / MPS / CPU возвращает модель без изменений. Контракт forward(x, mask)
    сохраняется: DataParallel разбивает батч по dim 0 и собирает выход обратно.
    """
    n_gpu = torch.cuda.device_count()
    if n_gpu > 1:
        print(f"DataParallel: используем {n_gpu} CUDA-устройств")
        return nn.DataParallel(model)
    return model


def cuda_cleanup():
    """Сбросить мусор Python и освободить кэш CUDA-аллокатора (борьба с фрагментацией VRAM)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# %%
# ====================================================================================
# 2. Инженерия признаков
# ====================================================================================
def select_indices(L, T, day, strategy, augment):
    """Вернуть отсортированные по времени индексы (<= T) для кривой длины L (> T).

    augment=False (val/test): детерминированно ПЕРВЫЕ T наблюдений — одинаково для всех стратегий.
    augment=True  (train): аугментация согласно `strategy`:
      - "random_subset" : случайное подмножество T точек (свежее на каждой эпохе), хронологический порядок;
      - "random_window" : случайное окно из T ПОДРЯД идущих наблюдений;
      - "day_bins"      : случайно выбираем дни-бины целиком, копим до T точек,
                          излишки последнего бина выкидываем, итог сортируем по времени.
    `day` — целочисленные id дней (floor(mjd - mjd[0])) длины L.
    """
    if not augment:
        return np.arange(T)
    if strategy == "random_subset":
        return torch.randperm(L)[:T].sort().values.numpy()
    if strategy == "random_window":
        start = int(torch.randint(0, L - T + 1, (1,)).item())
        return np.arange(start, start + T)
    if strategy == "day_bins":
        uniq_days = np.unique(day)                       # отсортированные id дней
        order = uniq_days[torch.randperm(len(uniq_days)).numpy()]
        kept = []
        for d in order:
            kept.extend(np.nonzero(day == d)[0].tolist())
            if len(kept) >= T:
                break
        return np.sort(np.asarray(kept[:T], dtype=np.int64))
    raise ValueError(f"unknown STRATEGY: {strategy!r}")


class LightCurveDataset(Dataset):
    """Хранит кривые ПОЛНОЙ длины; обрезка/паддинг/аугментация до max_length — в __getitem__.

    Для L > max_length стратегия выбирается через `strategy` (см. select_indices):
    train (augment=True) — аугментация; val/test (augment=False) — первые max_length точек.
    Короткие кривые дополняются нулями. expansion_factor>1 повторяет длинные кривые в датасете.
    """

    def __init__(self, sequences, days, labels, max_length, augment, strategy, expansion_factor=1, mjd_col=None):
        self.sequences = sequences
        self.days = days
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.max_length = max_length
        self.augment = augment
        self.strategy = strategy
        self.mjd_col = mjd_col            # индекс столбца mjd_delta для переанкоривания времени (None → выкл.)
        if augment and expansion_factor > 1:
            self.index_map = []
            for i, seq in enumerate(sequences):
                reps = expansion_factor if seq.shape[0] > max_length else 1
                self.index_map.extend([i] * reps)
        else:
            self.index_map = list(range(len(sequences)))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, j):
        i = self.index_map[j]
        seq = self.sequences[i]
        day = self.days[i]
        L, F = seq.shape
        T = self.max_length
        if L > T:
            idx = select_indices(L, T, day, self.strategy, self.augment)
            seq = seq[idx]
            L = T
        # Переанкоривание времени: после подвыборки mjd_delta пересчитывается относительно
        # ПЕРВОЙ оставшейся точки (вычитаем минимум). Иначе окно из середины/конца кривой даёт
        # абсолютные времена, которых нет в детерминированной val/test-обрезке (первые T точек)
        # → train/eval skew. Для val и коротких кривых первая точка уже имеет mjd_delta = 0,
        # поэтому операция ничего не меняет (eval-распределение сохраняется).
        if self.mjd_col is not None and L > 0:
            seq = seq.copy()
            seq[:, self.mjd_col] -= seq[0, self.mjd_col]
        padded = np.zeros((T, F), dtype=np.float32)
        padded[:L] = seq
        mask = np.arange(T) >= L              # True = padding
        return torch.from_numpy(padded), torch.from_numpy(mask), self.labels[i]


def _build_lightcurve_sample(row, class_to_target, feature_cols, max_length):
    # max_length больше не используется (обрезка/аугментация перенесены в LightCurveDataset);
    # параметр сохранён для совместимости с вызывающим кодом.
    lc = row.lightcurve
    target = class_to_target[row.object_class]

    mjd = np.asarray(lc["mjd"], dtype=np.float32)
    if len(mjd) == 0:
        return None
    passband = np.asarray(lc["passband"])
    flux = np.asarray(lc["flux"], dtype=np.float32)
    flux_err = np.asarray(lc["flux_err"], dtype=np.float32)
    lgwave = np.asarray(lc["lgwave"], dtype=np.float32)

    order = np.lexsort((lgwave, mjd))
    mjd = mjd[order]
    passband = passband[order]
    flux = flux[order]
    flux_err = flux_err[order]
    lgwave = lgwave[order]

    mjd_delta = mjd - mjd[0]
    flux_scaled = np.zeros_like(flux, dtype=np.float32)
    flux_err_scaled = np.zeros_like(flux_err, dtype=np.float32)
    flux_mean_log = np.zeros_like(flux, dtype=np.float32)
    flux_std_log = np.zeros_like(flux, dtype=np.float32)

    for pb in np.unique(passband):
        idx = passband == pb
        mean = flux[idx].mean(dtype=np.float64)
        std = flux[idx].std(dtype=np.float64, ddof=1) if idx.sum() > 1 else np.nan

        flux_mean_log[idx] = np.sign(mean) * np.log1p(abs(mean))
        if np.isfinite(std):
            flux_std_log[idx] = np.log1p(std)
        if np.isfinite(std) and std > 0:
            flux_scaled[idx] = (flux[idx] - mean) / std
            flux_err_scaled[idx] = flux_err[idx] / std

    feature_map = {
        "mjd_delta": mjd_delta,
        "lgwave": lgwave,
        "flux_scaled": flux_scaled,
        "flux_err_scaled": flux_err_scaled,
        "flux_mean_log": flux_mean_log,
        "flux_std_log": flux_std_log,
    }
    seq = np.column_stack([feature_map[c] for c in feature_cols]).astype(np.float32, copy=False)
    day = np.floor(mjd_delta).astype(np.int32)   # id дня (0 = первый день кривой) — для day_bins
    return seq, day, target                       # полная (L, F); обрезка/аугментация — в LightCurveDataset


def _iter_chunks(iterable, chunk_size):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _build_sequence_chunk(rows, class_to_target, feature_cols, max_length):
    sequences, days, labels = [], [], []
    for row in rows:
        sample = _build_lightcurve_sample(row, class_to_target, feature_cols, max_length)
        if sample is None:
            continue
        seq, day, target = sample
        sequences.append(seq)
        days.append(day)
        labels.append(target)
    return sequences, days, labels


def build_sequences(df, feature_cols=ALL_FEATURE_COLS, max_length=MAX_LENGTH,
                    class_to_target=None, n_jobs=N_JOBS,
                    chunk_size=PREPROCESS_CHUNK_SIZE):
    """Развернуть кривые блеска в списки полноразмерных массивов признаков.

    Тяжёлая операция: запускается один раз на split. Считает сразу ВСЕ признаки из
    `ALL_FEATURE_COLS`, чтобы потом эксперименты могли дёшево срезать нужное подмножество.
    Кривые НЕ обрезаются — обрезка/паддинг/аугментация перенесены в LightCurveDataset.

    Returns dict: sequences, days, labels, class_to_target, target_to_class, feature_cols.
    """
    feature_cols = list(feature_cols)
    if class_to_target is None:
        class_to_target = {c: i for i, c in enumerate(sorted(df["object_class"].unique()))}
    target_to_class = {int(t): c for c, t in class_to_target.items()}

    chunks = _iter_chunks(df.itertuples(index=False), chunk_size)
    if n_jobs == 1:
        results = [
            _build_sequence_chunk(chunk, class_to_target, feature_cols, max_length)
            for chunk in chunks
        ]
    else:
        results = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_build_sequence_chunk)(chunk, class_to_target, feature_cols, max_length)
            for chunk in chunks
        )

    sequences, days, labels = [], [], []
    for chunk_sequences, chunk_days, chunk_labels in results:
        sequences.extend(chunk_sequences)
        days.extend(chunk_days)
        labels.extend(chunk_labels)
    del results
    gc.collect()

    return {
        "sequences": sequences,                       # список (L_i, F) float32 массивов полной длины
        "days": days,                                 # список (L_i,) int32
        "labels": np.asarray(labels, dtype=np.int64),
        "class_to_target": class_to_target,
        "target_to_class": target_to_class,
        "feature_cols": feature_cols,
    }


def prepare_splits(max_length, *, class_to_target=None):
    """Перечитать parquet и развернуть train/val в списки полноразмерных кривых."""
    df_train = pd.read_parquet(train_path)
    df_val   = pd.read_parquet(val_path)
    train_prep = build_sequences(df_train, class_to_target=class_to_target, max_length=max_length)
    val_prep   = build_sequences(df_val, class_to_target=train_prep["class_to_target"], max_length=max_length)
    del df_train, df_val
    gc.collect()
    return train_prep, val_prep


def batch_size_for_length(seq_len):
    """Batch под длину последовательности (память ~ batch*length)."""
    if BATCH_SIZE_OVERRIDE is not None:
        return BATCH_SIZE_OVERRIDE
    return 1024 if seq_len <= 512 else 256


def slice_features(prepared, cols):
    """Срез нужных столбцов признаков из списка полноразмерных кривых (дёшево, без перепаковки)."""
    idx = [prepared["feature_cols"].index(c) for c in cols]
    return [s[:, idx] for s in prepared["sequences"]]


def make_loaders(train_prep, val_prep, cols, batch_size):
    """Построить train/val DataLoader'ы под выбранный набор признаков `cols`."""
    cols = list(cols)
    mjd_col = cols.index("mjd_delta") if "mjd_delta" in cols else None
    train_ds = LightCurveDataset(slice_features(train_prep, cols), train_prep["days"], train_prep["labels"],
                                 MAX_LENGTH, augment=True, strategy=STRATEGY, expansion_factor=EXPANSION_FACTOR,
                                 mjd_col=mjd_col)
    val_ds = LightCurveDataset(slice_features(val_prep, cols), val_prep["days"], val_prep["labels"],
                               MAX_LENGTH, augment=False, strategy=STRATEGY, mjd_col=mjd_col)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, len(cols)


# %%
# ====================================================================================
# 3. Обучение и оценка
# ====================================================================================
def _epoch_bar(loader, desc):
    """tqdm-обёртка над загрузчиком. В batch-режиме (не tty) прогресс-бары отключаются,
    чтобы не засорять SLURM-лог — по-эпохные лоссы всё равно печатаются ниже."""
    return tqdm(loader, desc=desc, unit="batch", leave=False, disable=not sys.stderr.isatty())


def train_model(
    model,
    train_loader,
    val_loader,
    *,
    epochs=NUM_EPOCHS,
    early_stopping=True,
    patience=PATIENCE,
    min_delta=MIN_DELTA,
    lr=1e-3,
    weight_decay=1e-4,
    warmup_frac=0.05,
    class_weights=None,
    device=device,
    verbose=True,
):
    """Обучить модель с ранней остановкой; вернуть лучшие веса в `model`.

    LR-расписание: линейный warmup 0→lr на первых `warmup_frac` шагов, затем
    cosine-decay до 0 к концу обучения. Шаг шедулера — по батчам (per-step).

    Returns history: {train_losses, val_losses, best_epoch, best_val_loss}.
    """
    if class_weights is None:
        class_weights = CLASS_WEIGHTS  # глобальные веса классов (заданы в main после загрузки данных)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # --- LR warmup + cosine decay (per-step) ---
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps                       # линейный разогрев 0→1
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))  # cosine 1→0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_losses, val_losses = [], []
    best_val_loss, best_epoch, best_state = float("inf"), 0, None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        # --- train ---
        model.train()
        running_loss, n_batches = 0.0, 0
        train_bar = _epoch_bar(train_loader, f"Epoch {epoch:02d}/{epochs} [train]")
        for seqs, masks, lbls in train_bar:
            seqs, masks, lbls = seqs.to(device), masks.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(seqs, masks)
            loss = criterion(logits, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()  # per-step LR (warmup → cosine decay)
            running_loss += loss.item()
            n_batches += 1
            train_bar.set_postfix(loss=f"{running_loss / n_batches:.4f}")
        train_loss = running_loss / n_batches

        # --- val ---
        model.eval()
        running_loss, n_batches = 0.0, 0
        val_bar = _epoch_bar(val_loader, f"Epoch {epoch:02d}/{epochs} [val]")
        with torch.no_grad():
            for seqs, masks, lbls in val_bar:
                seqs, masks, lbls = seqs.to(device), masks.to(device), lbls.to(device)
                logits = model(seqs, masks)
                running_loss += criterion(logits, lbls).item()
                n_batches += 1
                val_bar.set_postfix(loss=f"{running_loss / n_batches:.4f}")
        val_loss = running_loss / n_batches

        epoch_time = time.perf_counter() - epoch_start
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
                  f"val_loss={val_loss:.4f} | {epoch_time:.1f}s", flush=True)

        cuda_cleanup()  # освобождаем кэш VRAM между эпохами (фрагментация копится за прогон)

        if val_loss < best_val_loss - min_delta:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if early_stopping and epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}: best_val_loss={best_val_loss:.4f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"Restored best model from epoch {best_epoch} with val_loss={best_val_loss:.4f}", flush=True)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


def plot_history(history, title=""):
    """Кривые train/val cross-entropy loss по эпохам (фигуру сохраняет caller через savefig)."""
    epochs = range(1, len(history["train_losses"]) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_losses"], label="train")
    plt.plot(epochs, history["val_losses"], label="val")
    if history.get("best_epoch"):
        plt.axvline(history["best_epoch"], color="grey", ls="--", lw=1, label=f"best (ep {history['best_epoch']})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Cross-entropy loss — {title}".rstrip(" —"))
    plt.legend()
    plt.tight_layout()


def evaluate(model, loader, num_classes=None, device=device):
    """Прогнать модель по loader и посчитать метрики классификации.

    Returns: {metrics: {...}, labels, preds, probs}.
    """
    num_classes = num_classes if num_classes is not None else NUM_CLASSES
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for seqs, masks, lbls in loader:
            seqs, masks = seqs.to(device), masks.to(device)
            logits = model(seqs, masks)
            all_probs.extend(torch.softmax(logits, dim=1).cpu().numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(lbls.numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    y_bin = label_binarize(all_labels, classes=np.arange(num_classes))

    per_class_auc = np.array([
        roc_auc_score(y_bin[:, k], all_probs[:, k])
        if 0 < y_bin[:, k].sum() < len(y_bin) and len(np.unique(all_probs[:, k])) > 1
        else np.nan
        for k in range(num_classes)
    ])

    metrics = {
        "Accuracy": accuracy_score(all_labels, all_preds),
        "Balanced Accuracy": balanced_accuracy_score(all_labels, all_preds),
        "Macro F1": f1_score(all_labels, all_preds, average="macro"),
        "Weighted F1": f1_score(all_labels, all_preds, average="weighted"),
        "ROC AUC (micro)": roc_auc_score(y_bin, all_probs, average="micro", multi_class="ovr"),
        "ROC AUC (macro)": np.nanmean(per_class_auc),
    }
    return {"metrics": metrics, "labels": all_labels, "preds": all_preds, "probs": all_probs}


def plot_confusion(labels, preds, class_names=None, title=""):
    """Матрица ошибок, нормированная по строкам (фигуру сохраняет caller через savefig)."""
    class_names = class_names if class_names is not None else CLASS_NAMES
    cm = confusion_matrix(labels, preds, labels=np.arange(len(class_names)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
        xticklabels=class_names, yticklabels=class_names, cbar=True,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion matrix (row-normalized) — {title}".rstrip(" —"))
    plt.tight_layout()


RESULTS = {}  # реестр результатов экспериментов для итогового сравнения


def run_experiment(name, model_cls, model_params, feature_cols, *, registry=RESULTS, **train_kwargs):
    """Полный прогон одного эксперимента: build loaders → model → train → eval.

    `input_dim` выводится автоматически из числа выбранных признаков.
    """
    feature_cols = list(feature_cols)
    seq_len = MAX_LENGTH
    batch_size = batch_size_for_length(seq_len)
    print(f"\n=== Experiment: {name} | features={feature_cols} | seq_len={seq_len} | batch={batch_size} ===", flush=True)
    train_loader, val_loader, input_dim = make_loaders(train_prep, val_prep, feature_cols, batch_size=batch_size)

    model = model_cls(input_dim=input_dim, num_classes=NUM_CLASSES, **model_params).to(device)
    model = parallelize_if_multigpu(model)  # nn.DataParallel при нескольких CUDA-устройствах
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_cls.__name__} | params={n_params:,} | input_dim={input_dim}", flush=True)

    history = train_model(model, train_loader, val_loader, **train_kwargs)
    result = evaluate(model, val_loader)

    # Не держим прошлые модели в VRAM между экспериментами.
    model = (model.module if isinstance(model, nn.DataParallel) else model).cpu()
    del train_loader, val_loader
    cuda_cleanup()

    registry[name] = {
        "name": name,
        "metrics": result["metrics"],
        "labels": result["labels"],
        "preds": result["preds"],
        "probs": result["probs"],
        "history": history,
        "feature_cols": feature_cols,
        "params": model_params,
        "n_params": n_params,
        "model": model,
    }
    save_run(registry[name])  # сразу печатаем метрики и сохраняем графики/историю на диск
    dump_all_results()        # пересобираем results.json/metrics.csv после КАЖДОГО эксперимента
    return registry[name]


# --- Сохранение результатов прогона (batch-режим: вместо show_* — print + savefig) ---
def _slug(name):
    return "".join(c if (c.isalnum()) else "_" for c in name).strip("_")


def save_run(run):
    """Напечатать метрики прогона в stdout и сохранить лосс-кривую + матрицу ошибок в OUTPUT_DIR."""
    name = run["name"]
    slug = _slug(name)
    hist = run["history"]

    # метрики -> stdout (SLURM-лог)
    print(f"--- Metrics: {name} ---", flush=True)
    for k, v in run["metrics"].items():
        print(f"    {k:18s}: {v:.4f}", flush=True)
    print(f"    best_epoch        : {hist['best_epoch']}", flush=True)
    print(f"    best_val_loss     : {hist['best_val_loss']:.4f}", flush=True)
    # полная история лоссов -> stdout
    print(f"    train_losses      : {[round(x, 4) for x in hist['train_losses']]}", flush=True)
    print(f"    val_losses        : {[round(x, 4) for x in hist['val_losses']]}", flush=True)

    # графики -> PNG
    plot_history(hist, title=name)
    plt.savefig(os.path.join(OUTPUT_DIR, f"loss_{slug}.png"), dpi=120, bbox_inches="tight")
    plt.close()

    plot_confusion(run["labels"], run["preds"], title=name)
    plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_{slug}.png"), dpi=120, bbox_inches="tight")
    plt.close()


def dump_all_results():
    """Сохранить метрики + историю лоссов всех экспериментов в results.json и metrics.csv,
    нарисовать сводную bar-диаграмму. Вызывается в конце прогона."""
    if not RESULTS:
        print("Реестр пуст — эксперименты не запускались.", flush=True)
        return

    # --- results.json: метрики + полная история лоссов (без тяжёлых тензоров/моделей) ---
    serializable = {}
    for name, r in RESULTS.items():
        serializable[name] = {
            "metrics": {k: float(v) for k, v in r["metrics"].items()},
            "history": {
                "train_losses": [float(x) for x in r["history"]["train_losses"]],
                "val_losses": [float(x) for x in r["history"]["val_losses"]],
                "best_epoch": int(r["history"]["best_epoch"]),
                "best_val_loss": float(r["history"]["best_val_loss"]),
            },
            "feature_cols": r["feature_cols"],
            "params": r["params"],
            "n_params": int(r["n_params"]),
        }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    # --- metrics.csv + сводная диаграмма ---
    table = pd.DataFrame({name: r["metrics"] for name, r in RESULTS.items()}).T
    table.to_csv(os.path.join(OUTPUT_DIR, "metrics.csv"))
    print("\n===== Сводная таблица метрик =====", flush=True)
    print(table.round(4).to_string(), flush=True)

    ax = table.plot(kind="bar", figsize=(12, 5))
    ax.set_ylabel("Score")
    ax.set_title("Сравнение метрик по экспериментам")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison.png"), dpi=120, bbox_inches="tight")
    plt.close()

    print(f"\nВсе результаты сохранены в: {OUTPUT_DIR}", flush=True)


# %%
# ====================================================================================
# 4. Модели
# ====================================================================================
class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (index-based, не обучается)."""

    def __init__(self, d_model, max_seq_len=2048):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def as_padding_mask(seqs, masks):
    """Привести маску к виду bool с True ТОЛЬКО на паддинге."""
    if masks is None:
        return torch.zeros(seqs.shape[:2], dtype=torch.bool, device=seqs.device)

    masks = masks.to(device=seqs.device)
    if masks.ndim == 3:
        masks = masks.squeeze(-1)
    if masks.dtype != torch.bool:
        masks = masks > 0

    # Эвристика: первый шаг обычно реальное наблюдение. Если он в основном True,
    # пришла "маска валидных токенов" — инвертируем в маску паддинга.
    if masks[:, 0].float().mean().item() > 0.5:
        masks = ~masks

    return masks.bool()


class TransformerLinear(nn.Module):
    """Baseline: input norm/proj -> positional encoding -> TransformerEncoder -> masked mean pool -> Linear."""

    def __init__(self, input_dim, num_classes, d_model=128, nhead=4, num_layers=2,
                 dim_feedforward=256, dropout=0.1, activation="relu", max_seq_len=2048):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=activation, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, num_classes),
        )

    def forward(self, x, mask=None):
        padding_mask = as_padding_mask(x, mask)
        out = self.input_norm(x.float())
        out = self.input_proj(out)
        out = self.pos_encoding(out)
        out = self.transformer(out, src_key_padding_mask=padding_mask)

        # Mean-pool только по реальным наблюдениям, паддинг не учитываем.
        valid = ~padding_mask
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1)
        out = (out * valid.unsqueeze(-1)).sum(dim=1) / denom
        return self.classifier(out)


def masked_stats_pool(out, valid):
    """Masked mean/max/std пулинг по валидным шагам. out: (B,T,D), valid: (B,T) bool -> (B, 3D)."""
    counts = valid.sum(1, keepdim=True).clamp(min=1)
    valid_f = valid.unsqueeze(-1)
    mean_pool = (out * valid_f).sum(1) / counts
    max_pool = out.masked_fill(~valid_f, -torch.inf).max(1).values
    var_pool = ((out - mean_pool.unsqueeze(1)).pow(2) * valid_f).sum(1) / counts
    std_pool = torch.sqrt(var_pool + 1e-6)
    return mean_pool, max_pool, std_pool


def make_head(pooled_dim, out_dim, num_classes, *, activation="relu", expand=False, dropout=0.1):
    """MLP-голова классификатора. activation: 'relu'|'gelu'."""
    act = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
    if expand:
        h1, h2 = pooled_dim * 4, pooled_dim
        return nn.Sequential(
            nn.Linear(pooled_dim, h1), act(), nn.Dropout(dropout),
            nn.Linear(h1, h2), act(), nn.Dropout(dropout),
            nn.Linear(h2, num_classes),
        )
    return nn.Sequential(
        nn.Linear(pooled_dim, out_dim), act(), nn.Dropout(dropout),
        nn.Linear(out_dim, num_classes),
    )


class TransformerDeep(nn.Module):
    """Deeper TransformerEncoder + masked mean/max/std pooling -> MLP head."""

    def __init__(self, input_dim, num_classes, d_model=128, nhead=4, num_layers=4,
                 dim_feedforward=512, dropout=0.1, head_activation="relu", head_expand=False,
                 max_seq_len=2048):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=head_activation, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False,
        )

        pooled_dim = d_model * 3  # mean/max/std
        self.head = make_head(pooled_dim, d_model, num_classes,
                              activation=head_activation, expand=head_expand, dropout=dropout)

    def forward(self, x, mask=None):
        padding_mask = as_padding_mask(x, mask)
        out = self.input_norm(x.float())
        out = self.input_proj(out)
        out = self.pos_encoding(out)
        out = self.transformer(out, src_key_padding_mask=padding_mask)

        valid = ~padding_mask
        mean_pool, max_pool, std_pool = masked_stats_pool(out, valid)
        pooled = torch.cat([mean_pool, max_pool, std_pool], dim=1)
        return self.head(pooled)


class ConvTransformer(nn.Module):
    """Conv1d feature extractor along time -> TransformerEncoder -> masked mean/max/std pool -> MLP head."""

    def __init__(self, input_dim, num_classes, conv_channels=128, kernel_size=5, n_conv=2,
                 d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                 head_activation="relu", head_expand=True, max_seq_len=2048):
        super().__init__()
        convs, in_ch = [], input_dim
        for _ in range(n_conv):
            convs += [nn.Conv1d(in_ch, conv_channels, kernel_size, padding="same"), nn.ReLU()]
            in_ch = conv_channels
        self.conv = nn.Sequential(*convs)

        self.input_proj = nn.Linear(conv_channels, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=head_activation, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False,
        )

        pooled_dim = d_model * 3  # mean/max/std
        self.head = make_head(pooled_dim, d_model, num_classes,
                              activation=head_activation, expand=head_expand, dropout=dropout)

    def forward(self, x, mask=None):
        padding_mask = as_padding_mask(x, mask)
        valid = ~padding_mask
        x = x.float() * valid.unsqueeze(-1)              # обнуляем padding, чтобы свёртки не текли
        out = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B,T,conv_channels)

        out = self.input_proj(out)
        out = self.pos_encoding(out)
        out = self.transformer(out, src_key_padding_mask=padding_mask)

        mean_pool, max_pool, std_pool = masked_stats_pool(out, valid)
        pooled = torch.cat([mean_pool, max_pool, std_pool], dim=1)
        return self.head(pooled)


BASE_FEATURES = ["mjd_delta", "lgwave", "flux_scaled", "flux_err_scaled"]


# %%
# ====================================================================================
# Точка входа
# ====================================================================================
def main():
    global train_prep, val_prep, train_labels, class_to_target, target_to_class
    global NUM_CLASSES, CLASS_WEIGHTS, CLASS_NAMES, MAX_LENGTH, BATCH_SIZE_OVERRIDE

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"device = {device}", flush=True)
    print(f"DATA_DIR = {DATA_DIR}", flush=True)
    print(f"OUTPUT_DIR = {OUTPUT_DIR}", flush=True)
    print(f"NUM_EPOCHS = {NUM_EPOCHS} | PATIENCE = {PATIENCE} | N_JOBS = {N_JOBS} | "
          f"STRATEGY = {STRATEGY} | EXPANSION_FACTOR = {EXPANSION_FACTOR}", flush=True)

    # --- 1. Загрузка данных + тяжёлая распаковка (один раз на split) ---
    starembed_df_train = pd.read_parquet(train_path)
    starembed_df_val = pd.read_parquet(val_path)

    train_prep = build_sequences(starembed_df_train)
    val_prep = build_sequences(starembed_df_val, class_to_target=train_prep["class_to_target"])

    train_labels = train_prep["labels"]
    class_to_target = train_prep["class_to_target"]
    target_to_class = train_prep["target_to_class"]
    NUM_CLASSES = len(class_to_target)

    # веса классов для борьбы с дисбалансом (используются в CrossEntropyLoss)
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    class_weights = len(train_labels) / (NUM_CLASSES * np.maximum(class_counts, 1))
    CLASS_WEIGHTS = torch.tensor(class_weights, dtype=torch.float32, device=device)

    oc_to_name = starembed_df_train.set_index("object_class")["class_name"].to_dict()
    CLASS_NAMES = [oc_to_name[target_to_class[t]] for t in range(NUM_CLASSES)]

    del starembed_df_train, starembed_df_val
    gc.collect()

    print(f"Classes: {NUM_CLASSES}", flush=True)
    print(f"Train: {len(train_labels)}, Val: {len(val_prep['labels'])}", flush=True)
    print(f"sequences: {len(train_prep['sequences'])} кривых полной длины | "
          f"STRATEGY={STRATEGY} | EXPANSION_FACTOR={EXPANSION_FACTOR}", flush=True)

    # --- 4. Эксперименты (длина последовательности 512) ---
    # 4.1 Transformer + Linear (базовая модель)
    run_experiment(
        "1. Transformer+Linear",
        TransformerLinear,
        model_params=dict(d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.1),
        feature_cols=BASE_FEATURES,
    )

    # 4.2 Более глубокий Transformer с богатой головой
    run_experiment(
        "2. Deep Transformer",
        TransformerDeep,
        model_params=dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1),
        feature_cols=BASE_FEATURES,
        lr=3e-4,
    )

    # 4.3 Голова: GELU вместо ReLU
    run_experiment(
        "3. Deep Transformer GELU",
        TransformerDeep,
        model_params=dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                          head_activation="gelu", head_expand=False),
        feature_cols=BASE_FEATURES,
        lr=3e-4,
    )

    # 4.4 Расширяющая голова (ReLU). С этого эксперимента фиксируем батч 768 для длины 512.
    BATCH_SIZE_OVERRIDE = 768
    print(f"BATCH_SIZE_OVERRIDE = {BATCH_SIZE_OVERRIDE}", flush=True)
    run_experiment(
        "4. Deep Transformer wide-head",
        TransformerDeep,
        model_params=dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                          head_activation="relu", head_expand=True),
        feature_cols=BASE_FEATURES,
        lr=3e-4,
    )

    # 4.5 Расширяющая голова + GELU
    run_experiment(
        "5. Deep Transformer GELU wide-head",
        TransformerDeep,
        model_params=dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                          head_activation="gelu", head_expand=True),
        feature_cols=BASE_FEATURES,
        lr=3e-4,
    )

    # 4.6 Conv1d + Transformer
    run_experiment(
        "6. Conv1d+Transformer",
        ConvTransformer,
        model_params=dict(conv_channels=128, kernel_size=5, n_conv=2,
                          d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                          head_expand=True),
        feature_cols=BASE_FEATURES,
        lr=3e-4,
    )

    # 4.7 Лучшая архитектура + дополнительные признаки (полный набор)
    run_experiment(
        "7. Conv1d+Transformer +features",
        ConvTransformer,
        model_params=dict(conv_channels=128, kernel_size=5, n_conv=2,
                          d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                          head_expand=True),
        feature_cols=ALL_FEATURE_COLS,
        lr=3e-4,
    )

    # --- 5. Сводка по всем экспериментам (метрики + история лоссов на диск) ---
    dump_all_results()


# %%
if __name__ == "__main__":
    main()
