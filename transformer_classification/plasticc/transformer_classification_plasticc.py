#!/usr/bin/env python
# coding: utf-8
"""
Transformer-классификация астрономических объектов PLAsTiCC по кривым блеска.

Конвертировано из transformer_classification_plasticc.ipynb для запуска в batch-режиме
на HPC-кластере HSE (sbatch / SLURM). Обучает Deep Transformer (GELU wide-head) на
датасете PLAsTiCC (мульти-классовая классификация по `true_target`) в двух вариантах
позиционного кодирования: синусоидальном (sincos) и rotary (RoPE). Энкодер и голова в
обоих прогонах идентичны — отличается только способ внесения позиции, что даёт чистое
сравнение позиционных кодирований.

Отличия от ноутбука (batch-режим):
  * matplotlib работает через backend "Agg" — графики не показываются, а сохраняются
    в OUTPUT_DIR через savefig (требование кластера: pyplot ничего не рисует на экран).
  * Все лоссы (train/val по эпохам) и метрики печатаются в stdout (попадают в SLURM-лог)
    И дополнительно сохраняются на диск: results.json (метрики + история лоссов),
    metrics.csv (сводная таблица), plus PNG'и кривых лоссов и матриц ошибок.
    results.json / metrics.csv пересобираются ПОСЛЕ КАЖДОГО эксперимента — таймаут/сбой
    не теряет уже посчитанные результаты.
  * Пути к данным, число эпох, число воркеров и каталог вывода берутся из переменных
    окружения (см. блок «Конфигурация»), чтобы менять их из .sbatch.

Запуск локально:   python transformer_classification_plasticc.py
Запуск на кластере: sbatch transformer_classification_plasticc.sbatch
"""

import os
# Бороться с фрагментацией VRAM: позволяет аллокатору наращивать/сливать сегменты.
# ДОЛЖНО быть задано ДО инициализации CUDA (до import torch / первой CUDA-операции).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
import torch.nn.functional as F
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


# ====================================================================================
# Конфигурация (переопределяется через переменные окружения в .sbatch)
# ====================================================================================
DATA_DIR = os.path.expanduser(os.environ.get("DATA_DIR", "~/datasets/Plasticc"))
OUTPUT_DIR = os.path.expanduser(os.environ.get("OUTPUT_DIR", "./transformer_plasticc_results"))

train_path = os.path.join(DATA_DIR, "train_plasticc.parquet")
val_path   = os.path.join(DATA_DIR, "validation_plasticc.parquet")
test_path  = os.path.join(DATA_DIR, "test_plasticc.parquet")

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- global experiment config ---
MAX_LENGTH = 512                                          # длина последовательности (обрезка / padding)
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", 200))      # верхняя граница; ранняя остановка обычно срабатывает раньше
PATIENCE = int(os.environ.get("PATIENCE", 10))           # эпох без улучшения val-loss до остановки
MIN_DELTA = 1e-4                                          # минимальное улучшение, считающееся значимым
LR = float(os.environ.get("LR", 3e-4))                   # learning rate (трансформер тюнился на 3e-4); задаётся в .sbatch

# Препроцессинг
ALL_FEATURE_COLS = ("mjd_delta", "lgwave", "flux_scaled", "flux_err_scaled", "flux_mean_log", "flux_std_log")
N_JOBS = int(os.environ.get("N_JOBS", 4))
PREPROCESS_CHUNK_SIZE = 2048
BATCH_SIZE_OVERRIDE = int(os.environ["BATCH_SIZE"]) if os.environ.get("BATCH_SIZE") else None  # фиксация батча из .sbatch; пусто → авто по длине


def parallelize_if_multigpu(model):
    """Обернуть модель в nn.DataParallel при нескольких доступных CUDA-устройствах."""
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


# ====================================================================================
# 2. Инженерия признаков
# ====================================================================================
class LightCurveDataset(Dataset):
    """Хранит кривые ПОЛНОЙ длины (ragged); обрезка/паддинг до max_length делается в __getitem__.

    Это экономит память на больших датасетах (PLAsTiCC, ~2.45M кривых): вместо одного
    плотного тензора N x max_length x F (десятки ГБ) держим список массивов (L_i, F) фактической
    длины, а до max_length дополняем нулями уже на уровне отдельной выборки.

    Для длинных кривых (L > max_length):
      - augment=True  : случайное подмножество max_length точек, заново на каждой эпохе,
                        индексы сортируются → хронологический порядок сохраняется (аугментация train);
      - augment=False : первые max_length точек (детерминированно, для валидации/теста).
    Короткие кривые дополняются нулями до max_length.
    """

    def __init__(self, sequences, labels, max_length, augment):
        self.sequences = sequences            # список массивов (L_i, F) float32, переменная длина
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.max_length = max_length
        self.augment = augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        seq = self.sequences[i]
        L, F = seq.shape
        T = self.max_length
        if L > T:
            if self.augment:
                # свежее случайное подмножество на каждой эпохе, в хронологическом порядке
                idx = torch.randperm(L)[:T].sort().values.numpy()
            else:
                idx = np.arange(T)            # детерминированно: первые T точек (eval)
            seq = seq[idx]
            L = T
        padded = np.zeros((T, F), dtype=np.float32)
        padded[:L] = seq
        mask = np.arange(T) >= L              # True = паддинг
        return torch.from_numpy(padded), torch.from_numpy(mask), self.labels[i]


def _build_lightcurve_sample(row, class_to_target, feature_cols):
    lc = row.lightcurve
    target = class_to_target[row.true_target]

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
    return seq, target            # полная (L, F); обрезка/паддинг переехали в LightCurveDataset


def _iter_chunks(iterable, chunk_size):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _build_sequence_chunk(rows, class_to_target, feature_cols):
    sequences, labels = [], []
    for row in rows:
        sample = _build_lightcurve_sample(row, class_to_target, feature_cols)
        if sample is None:
            continue
        seq, target = sample
        sequences.append(seq)
        labels.append(target)
    return sequences, labels


def build_sequences(df, feature_cols=ALL_FEATURE_COLS, max_length=MAX_LENGTH,
                    class_to_target=None, n_jobs=N_JOBS,
                    chunk_size=PREPROCESS_CHUNK_SIZE):
    """Развернуть кривые блеска в список последовательностей ПОЛНОЙ длины `(L_i, F)` (ragged).

    Тяжёлая операция: запускается один раз на split. Считает сразу ВСЕ признаки из
    `ALL_FEATURE_COLS`. Обрезку до длины и паддинг делает `LightCurveDataset` на каждой
    выборке, поэтому `max_length` оставлен в сигнатуре для совместимости, но не используется.

    Returns dict: sequences (список массивов), labels, class_to_target, target_to_class, feature_cols.
    """
    feature_cols = list(feature_cols)
    if class_to_target is None:
        class_to_target = {c: i for i, c in enumerate(sorted(df["true_target"].unique()))}
    target_to_class = {int(t): c for c, t in class_to_target.items()}

    chunks = _iter_chunks(df.itertuples(index=False), chunk_size)
    if n_jobs == 1:
        results = [
            _build_sequence_chunk(chunk, class_to_target, feature_cols)
            for chunk in chunks
        ]
    else:
        results = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_build_sequence_chunk)(chunk, class_to_target, feature_cols)
            for chunk in chunks
        )

    sequences, labels = [], []
    for chunk_sequences, chunk_labels in results:
        sequences.extend(chunk_sequences)
        labels.extend(chunk_labels)
    del results
    gc.collect()

    return {
        "sequences": sequences,                       # список (L_i, F) float32 массивов
        "labels": np.asarray(labels, dtype=np.int64),
        "class_to_target": class_to_target,
        "target_to_class": target_to_class,
        "feature_cols": feature_cols,
    }


def batch_size_for_length(seq_len):
    """Batch под длину последовательности (память ~ batch*length)."""
    if BATCH_SIZE_OVERRIDE is not None:
        return BATCH_SIZE_OVERRIDE
    return 1024 if seq_len <= 512 else 256


def slice_features(prepared, cols):
    """Срез нужных столбцов признаков из списка последовательностей полной длины (ragged)."""
    idx = [prepared["feature_cols"].index(c) for c in cols]
    return [s[:, idx] for s in prepared["sequences"]]


def make_loaders(train_prep, val_prep, cols, batch_size, max_length=MAX_LENGTH):
    """Построить train/val DataLoader'ы под выбранный набор признаков `cols`.

    Train — со случайной подвыборкой точек для длинных кривых (augment=True, заново каждую
    эпоху); val — детерминированная обрезка (augment=False). Returns: (train_loader, val_loader, input_dim).
    """
    cols = list(cols)
    train_ds = LightCurveDataset(slice_features(train_prep, cols), train_prep["labels"],
                                 max_length, augment=True)
    val_ds = LightCurveDataset(slice_features(val_prep, cols), val_prep["labels"],
                               max_length, augment=False)
    # drop_last=True: каждый train-батч ровно batch_size (стабильная нагрузка на VRAM/планировщик).
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, len(cols)


# ====================================================================================
# 3. Обучение и оценка
# ====================================================================================
def _epoch_bar(loader, desc):
    """tqdm-обёртка. В batch-режиме (не tty) прогресс-бары отключаются, чтобы не засорять
    SLURM-лог — по-эпохные лоссы всё равно печатаются ниже."""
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
    lr=LR,
    weight_decay=1e-4,
    class_weights=None,
    device=device,
    verbose=True,
):
    """Обучить модель с ранней остановкой; вернуть лучшие веса в `model`.

    Returns history: {train_losses, val_losses, best_epoch, best_val_loss}.
    """
    if class_weights is None:
        class_weights = CLASS_WEIGHTS  # глобальные веса классов (заданы в main после загрузки данных)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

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
    plt.figure(figsize=(10, 9))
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
    seq_len = MAX_LENGTH  # обрезка/паддинг до этой длины делается в LightCurveDataset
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
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def save_run(run):
    """Напечатать метрики прогона в stdout и сохранить лосс-кривую + матрицу ошибок в OUTPUT_DIR."""
    name = run["name"]
    slug = _slug(name)
    hist = run["history"]

    print(f"--- Metrics: {name} ---", flush=True)
    for k, v in run["metrics"].items():
        print(f"    {k:18s}: {v:.4f}", flush=True)
    print(f"    best_epoch        : {hist['best_epoch']}", flush=True)
    print(f"    best_val_loss     : {hist['best_val_loss']:.4f}", flush=True)
    print(f"    train_losses      : {[round(x, 4) for x in hist['train_losses']]}", flush=True)
    print(f"    val_losses        : {[round(x, 4) for x in hist['val_losses']]}", flush=True)

    plot_history(hist, title=name)
    plt.savefig(os.path.join(OUTPUT_DIR, f"loss_{slug}.png"), dpi=120, bbox_inches="tight")
    plt.close()

    plot_confusion(run["labels"], run["preds"], title=name)
    plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_{slug}.png"), dpi=120, bbox_inches="tight")
    plt.close()


def dump_all_results():
    """Сохранить метрики + историю лоссов всех экспериментов в results.json и metrics.csv,
    нарисовать сводную bar-диаграмму. Вызывается после каждого эксперимента."""
    if not RESULTS:
        print("Реестр пуст — эксперименты не запускались.", flush=True)
        return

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

    print(f"Все результаты сохранены в: {OUTPUT_DIR}", flush=True)


# ====================================================================================
# 4. Модель — Deep Transformer (GELU wide-head), позиционное кодирование sincos / RoPE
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
    """Привести маску к виду bool с True ТОЛЬКО на паддинге.

    nn.TransformerEncoder ждёт src_key_padding_mask=True для паддинга; многие датасеты
    наоборот отдают attention_mask=True для валидных токенов. Хелпер принимает любую
    конвенцию и нормализует её (в этом ноутбуке маска уже в конвенции True=паддинг).
    """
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


# --- RoPE (rotary positional embedding) ---------------------------------------
# В отличие от синусоидального кодирования, RoPE не прибавляется ко входу, а
# поворачивает векторы query/key внутри self-attention, кодируя ОТНОСИТЕЛЬНЫЕ
# позиции. Поэтому для RoPE нужен собственный энкодер-слой: nn.TransformerEncoderLayer
# не даёт доступа к q/k.

class RotaryEmbedding(nn.Module):
    """Предрасчёт cos/sin таблиц для RoPE (LLaMA/HF-конвенция rotate_half)."""

    def __init__(self, head_dim, base=10000.0, max_seq_len=2048):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim должен быть чётным для RoPE"
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)            # (T, half)
        emb = torch.cat([freqs, freqs], dim=-1)     # (T, head_dim)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)  # (1, 1, T, head_dim)
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)

    def forward(self, seq_len):
        return self.cos[:, :, :seq_len], self.sin[:, :, :seq_len]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: (B, nhead, T, head_dim); cos, sin: (1, 1, T, head_dim)."""
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention с RoPE и маской паддинга (через SDPA)."""

    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, cos, sin, key_padding_mask=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.nhead, self.head_dim).transpose(1, 2)  # (B, h, T, hd)
        k = self.k_proj(x).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        attn_mask = None
        if key_padding_mask is not None:
            # SDPA: bool-маска True = «участвует во внимании». key_padding_mask True = паддинг → инвертируем.
            attn_mask = (~key_padding_mask)[:, None, None, :]  # (B, 1, 1, T)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )                                                       # (B, h, T, hd)
        out = out.transpose(1, 2).reshape(B, T, self.nhead * self.head_dim)
        return self.out_proj(out)


class RoPEEncoderLayer(nn.Module):
    """Pre-norm encoder layer (аналог nn.TransformerEncoderLayer norm_first=True), но с RoPE-вниманием."""

    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = RoPESelfAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = {"relu": F.relu, "gelu": F.gelu}[activation]

    def forward(self, x, cos, sin, key_padding_mask=None):
        x = x + self.dropout1(self.self_attn(self.norm1(x), cos, sin, key_padding_mask))
        h = self.norm2(x)
        h = self.linear2(self.dropout(self.activation(self.linear1(h))))
        x = x + self.dropout2(h)
        return x


class RoPETransformerEncoder(nn.Module):
    """Стек RoPE-слоёв. forward(x, src_key_padding_mask) совместим с nn.TransformerEncoder."""

    def __init__(self, d_model, nhead, num_layers, dim_feedforward,
                 dropout=0.1, activation="relu", max_seq_len=2048):
        super().__init__()
        self.rope = RotaryEmbedding(d_model // nhead, max_seq_len=max_seq_len)
        self.layers = nn.ModuleList([
            RoPEEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
            for _ in range(num_layers)
        ])

    def forward(self, x, src_key_padding_mask=None):
        cos, sin = self.rope(x.size(1))
        cos = cos.to(dtype=x.dtype, device=x.device)
        sin = sin.to(dtype=x.dtype, device=x.device)
        for layer in self.layers:
            x = layer(x, cos, sin, src_key_padding_mask)
        return x


def masked_stats_pool(out, valid):
    """Masked mean/max/std пулинг по валидным шагам. out: (B,T,D), valid: (B,T) bool -> три тензора (B,D)."""
    counts = valid.sum(1, keepdim=True).clamp(min=1)
    valid_f = valid.unsqueeze(-1)
    mean_pool = (out * valid_f).sum(1) / counts
    max_pool = out.masked_fill(~valid_f, -torch.inf).max(1).values
    var_pool = ((out - mean_pool.unsqueeze(1)).pow(2) * valid_f).sum(1) / counts
    std_pool = torch.sqrt(var_pool + 1e-6)
    return mean_pool, max_pool, std_pool


def make_head(pooled_dim, out_dim, num_classes, *, activation="relu", expand=False, dropout=0.1):
    """MLP-голова классификатора. activation: 'relu'|'gelu'.

    expand=False: pooled_dim -> out_dim -> num_classes (узкая).
    expand=True : pooled_dim -> pooled_dim*4 -> pooled_dim -> num_classes
                  (сначала расширение размерности, потом бутылочное горлышко).
    """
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
    """Deep TransformerEncoder + masked mean/max/std pooling -> MLP head.

    pos_encoding:
        'sincos' — синусоидальное кодирование на входе + nn.TransformerEncoder;
        'rope'   — rotary-кодирование внутри внимания (собственный энкодер RoPETransformerEncoder).
    Энкодер и голова идентичны в обоих режимах — отличается только способ внесения позиции.
    """

    def __init__(self, input_dim, num_classes, d_model=128, nhead=4, num_layers=4,
                 dim_feedforward=512, dropout=0.1, head_activation="relu", head_expand=False,
                 pos_encoding="sincos", max_seq_len=2048):
        super().__init__()
        self.pos_encoding_kind = pos_encoding
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, d_model)

        if pos_encoding == "sincos":
            self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, activation=head_activation, batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers, enable_nested_tensor=False,
            )
        elif pos_encoding == "rope":
            self.pos_encoding = None  # позиция вносится внутри внимания
            self.transformer = RoPETransformerEncoder(
                d_model=d_model, nhead=nhead, num_layers=num_layers,
                dim_feedforward=dim_feedforward, dropout=dropout,
                activation=head_activation, max_seq_len=max_seq_len,
            )
        else:
            raise ValueError(f"неизвестный pos_encoding: {pos_encoding!r} (ожидается 'sincos'|'rope')")

        pooled_dim = d_model * 3  # mean/max/std
        self.head = make_head(pooled_dim, d_model, num_classes,
                              activation=head_activation, expand=head_expand, dropout=dropout)

    def forward(self, x, mask=None):
        padding_mask = as_padding_mask(x, mask)
        out = self.input_norm(x.float())
        out = self.input_proj(out)
        if self.pos_encoding is not None:
            out = self.pos_encoding(out)
        out = self.transformer(out, src_key_padding_mask=padding_mask)

        valid = ~padding_mask
        mean_pool, max_pool, std_pool = masked_stats_pool(out, valid)
        pooled = torch.cat([mean_pool, max_pool, std_pool], dim=1)
        return self.head(pooled)


BASE_FEATURES = ["mjd_delta", "lgwave", "flux_scaled", "flux_err_scaled"]


# ====================================================================================
# Точка входа
# ====================================================================================
def main():
    global train_prep, val_prep, train_labels, class_to_target, target_to_class
    global NUM_CLASSES, CLASS_WEIGHTS, CLASS_NAMES

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"device = {device}", flush=True)
    print(f"DATA_DIR = {DATA_DIR}", flush=True)
    print(f"OUTPUT_DIR = {OUTPUT_DIR}", flush=True)
    print(f"NUM_EPOCHS = {NUM_EPOCHS} | PATIENCE = {PATIENCE} | LR = {LR} | "
          f"BATCH_SIZE_OVERRIDE = {BATCH_SIZE_OVERRIDE} | N_JOBS = {N_JOBS}", flush=True)

    # --- 1. Загрузка данных + тяжёлая распаковка (один раз на split) ---
    plasticc_df_train = pd.read_parquet(train_path)
    plasticc_df_val = pd.read_parquet(val_path)

    train_prep = build_sequences(plasticc_df_train)
    val_prep = build_sequences(plasticc_df_val, class_to_target=train_prep["class_to_target"])

    train_labels = train_prep["labels"]
    class_to_target = train_prep["class_to_target"]
    target_to_class = train_prep["target_to_class"]
    NUM_CLASSES = len(class_to_target)

    # веса классов для борьбы с дисбалансом (используются в CrossEntropyLoss)
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    class_weights = len(train_labels) / (NUM_CLASSES * np.maximum(class_counts, 1))
    CLASS_WEIGHTS = torch.tensor(class_weights, dtype=torch.float32, device=device)

    # В PLAsTiCC нет столбца class_name → имя класса = строковый код true_target.
    oc_to_name = {c: str(c) for c in class_to_target}
    CLASS_NAMES = [oc_to_name[target_to_class[t]] for t in range(NUM_CLASSES)]

    del plasticc_df_train, plasticc_df_val
    gc.collect()

    train_lengths = np.fromiter((len(s) for s in train_prep["sequences"]), dtype=np.int64)
    print(f"Classes: {NUM_CLASSES}", flush=True)
    print(f"Train: {len(train_labels)}, Val: {len(val_prep['labels'])}", flush=True)
    print(f"feature_cols: {train_prep['feature_cols']}", flush=True)
    print(f"seq lengths (train): min={train_lengths.min()} median={np.median(train_lengths):.0f} "
          f"mean={train_lengths.mean():.1f} max={train_lengths.max()}", flush=True)

    # --- 4. Эксперименты: Deep Transformer GELU wide-head, sincos vs RoPE ---
    # Тело модели (энкодер + расширяющая GELU-голова) одинаково; меняется только pos_encoding.
    base_params = dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                       head_activation="gelu", head_expand=True)

    # 5a. Синусоидальное (sincos) позиционное кодирование
    run_experiment(
        "5. Deep Transformer GELU wide-head (sincos)",
        TransformerDeep,
        model_params=dict(**base_params, pos_encoding="sincos"),
        feature_cols=BASE_FEATURES,
        lr=LR,
    )

    # 5b. RoPE (rotary) позиционное кодирование
    run_experiment(
        "5. Deep Transformer GELU wide-head (rope)",
        TransformerDeep,
        model_params=dict(**base_params, pos_encoding="rope"),
        feature_cols=BASE_FEATURES,
        lr=LR,
    )

    # --- 5. Сводка (на диск пишется уже после каждого прогона) ---
    dump_all_results()


if __name__ == "__main__":
    main()
