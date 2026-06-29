"""
Feature engineering for the StarEmbed lightcurve classification pipeline.

>>> FROZEN IN THIS TEMPLATE — DO NOT EDIT <<<
The auto-research agent may NOT change this file. The feature set is fixed to the
first-baseline four channels so that every experiment compares LSTM *models*
on identical inputs. Editable surface = `model.py` only (see AUTORESEARCH.md).

The four fixed features (input_dim == 4):
    mjd_delta        time since the object/passband's first observation
    lgwave           log passband wavelength (chromatic channel id)
    flux_scaled      per-(object, passband) z-scored flux
    flux_err_scaled  flux error scaled by the same per-(object, passband) std

Public contract (the training harness imports these symbols and nothing else):

    PAD_LENGTH: int                          # max sequence length
    FEATURE_COLS: tuple[str, ...]            # produced feature columns; len == input_dim
    build_dataset(df, class_to_target=None) -> dict

`build_dataset` returns a dict with:
    sequences        : np.float32 [N, PAD_LENGTH, len(FEATURE_COLS)]
    padding_mask     : np.bool_   [N, PAD_LENGTH]   True at PAD positions
    labels           : np.int64   [N]               target ids in [0, C)
    class_to_target  : dict[int, int]               object_class -> target
    target_to_class  : dict[int, int]               inverse map
    feature_cols     : list[str]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAD_LENGTH: int = 512
FEATURE_COLS: tuple[str, ...] = ('mjd_delta', 'lgwave', 'flux_scaled', 'flux_err_scaled')


def _expand_lightcurves(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        lc = row['lightcurve']
        if lc is None:
            continue
        n = len(lc['mjd'])
        for i in range(n):
            rows.append({
                'object_id': row['object_id'],
                'object_class': row['object_class'],
                'passband': lc['passband'][i],
                'mjd': lc['mjd'][i],
                'flux': lc['flux'][i],
                'flux_err': lc['flux_err'][i],
                'lgwave': lc['lgwave'][i],
            })
    return pd.DataFrame(rows)


def _safe_scale_flux(df: pd.DataFrame) -> pd.DataFrame:
    flux_stats = df.groupby(['object_id', 'passband'])['flux'].agg(['mean', 'std'])
    df = df.join(flux_stats, on=['object_id', 'passband'])
    std = df['std'].replace(0, np.nan)
    df['flux_scaled'] = (df['flux'] - df['mean']) / std
    df['flux_err_scaled'] = df['flux_err'] / std
    df[['flux_scaled', 'flux_err_scaled']] = df[['flux_scaled', 'flux_err_scaled']].fillna(0)
    df.drop(['mean', 'std'], axis=1, inplace=True)
    return df


def _build_class_to_target(object_classes: np.ndarray) -> dict[int, int]:
    classes = sorted(np.unique(object_classes).tolist())
    return {int(c): i for i, c in enumerate(classes)}


def build_dataset(
    df: pd.DataFrame,
    class_to_target: dict[int, int] | None = None,
) -> dict:
    expanded = _expand_lightcurves(df)
    expanded.sort_values(['object_id', 'passband', 'mjd'], inplace=True)
    expanded['mjd_delta'] = (
        expanded.groupby(['object_id', 'passband'])['mjd'].transform(lambda x: x - x.iloc[0])
    )
    expanded = _safe_scale_flux(expanded)

    object_classes_per_id = (
        expanded.groupby('object_id', sort=False)['object_class'].first()
    )
    if class_to_target is None:
        class_to_target = _build_class_to_target(object_classes_per_id.values)
    target_to_class = {int(t): int(c) for c, t in class_to_target.items()}

    n_features = len(FEATURE_COLS)
    sequences: list[np.ndarray] = []
    lengths: list[int] = []
    labels: list[int] = []

    for object_id, obj_df in expanded.groupby('object_id', sort=False):
        obj_df = obj_df.sort_values('mjd')
        seq = obj_df.loc[:, list(FEATURE_COLS)].to_numpy(dtype=np.float32)[:PAD_LENGTH]
        length = len(seq)
        if length == 0:
            continue
        cls = int(obj_df['object_class'].iloc[0])
        if cls not in class_to_target:
            # Class not seen in train; skip silently.
            continue
        padded = np.zeros((PAD_LENGTH, n_features), dtype=np.float32)
        padded[:length] = seq
        sequences.append(padded)
        lengths.append(length)
        labels.append(class_to_target[cls])

    sequences_arr = np.asarray(sequences, dtype=np.float32) if sequences else \
        np.zeros((0, PAD_LENGTH, n_features), dtype=np.float32)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    positions = np.arange(PAD_LENGTH)
    padding_mask = positions[None, :] >= lengths_arr[:, None]
    padding_mask = padding_mask.astype(np.bool_)

    return {
        'sequences': sequences_arr,
        'padding_mask': padding_mask,
        'labels': labels_arr,
        'class_to_target': class_to_target,
        'target_to_class': target_to_class,
        'feature_cols': list(FEATURE_COLS),
    }
