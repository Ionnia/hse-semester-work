"""
Feature engineering for the StarEmbed lightcurve classification pipeline.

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

Auto-research agents may modify this file freely as long as the contract holds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAD_LENGTH: int = 512
FEATURE_COLS: tuple[str, ...] = (
    'mjd_delta_log',
    'dt_prev_log',
    'chrom_flux',
    'flux_err_scaled',
    'flux_mean_log',
    'flux_std_log',
    'snap_bolo_flux',
    'snap_nbands',
    'snap_resid',
    'fft_period_log',
    'fft_peak_power',
    'fft_periodicity',
    'aperiodic_roughness',
    'phase_sin',
    'phase_cos',
)

FFT_N: int = 128


def _expand_lightcurves(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df['lightcurve'].notna()]
    if len(df) == 0:
        return pd.DataFrame(
            columns=['object_id', 'object_class', 'passband',
                     'mjd', 'flux', 'flux_err', 'lgwave', 'period']
        )

    lcs = df['lightcurve'].to_list()
    lengths = np.fromiter((len(lc['mjd']) for lc in lcs), dtype=np.int64, count=len(lcs))
    if lengths.sum() == 0:
        return pd.DataFrame(
            columns=['object_id', 'object_class', 'passband',
                     'mjd', 'flux', 'flux_err', 'lgwave', 'period']
        )

    def _cat(field):
        return np.concatenate([np.asarray(lc[field]) for lc in lcs])

    # Catalog `period` (true period, 100% populated) is carried per-event so we
    # can fold each event onto the true period in `_add_fft_features`. Kept float64
    # for the fold: mjd_delta/period reaches ~1e4, so the period value itself needs
    # full precision to keep (mjd/period) mod 1 accurate to <1e-5. This single
    # column is dropped early (right after phase_sin/cos are written) so it never
    # persists to the build's peak RSS.
    if 'period' in df.columns:
        period_per_obj = df['period'].to_numpy(dtype=np.float64)
    else:
        period_per_obj = np.full(len(df), np.nan, dtype=np.float64)

    return pd.DataFrame({
        'object_id': np.repeat(df['object_id'].to_numpy(), lengths),
        'object_class': np.repeat(df['object_class'].to_numpy(), lengths),
        'passband': _cat('passband'),
        'mjd': _cat('mjd'),
        'flux': _cat('flux'),
        'flux_err': _cat('flux_err'),
        'lgwave': _cat('lgwave'),
        'period': np.repeat(period_per_obj, lengths),
    })


def _safe_scale_flux(df: pd.DataFrame) -> pd.DataFrame:
    flux_stats = df.groupby(['object_id', 'passband'])['flux'].agg(['mean', 'std'])
    df = df.join(flux_stats, on=['object_id', 'passband'])
    mean = df['mean'].fillna(0)
    std_nonnegative = df['std'].clip(lower=0).fillna(0)
    df['flux_mean_log'] = np.sign(mean) * np.log1p(np.abs(mean))
    df['flux_std_log'] = np.log1p(std_nonnegative)
    std = df['std'].replace(0, np.nan)
    df['flux_scaled'] = (df['flux'] - df['mean']) / std
    df['flux_err_scaled'] = df['flux_err'] / std
    scaled_cols = ['flux_scaled', 'flux_err_scaled', 'flux_mean_log', 'flux_std_log']
    df[scaled_cols] = df[scaled_cols].replace([np.inf, -np.inf], 0).fillna(0)
    df.drop(['mean', 'std'], axis=1, inplace=True)
    return df


def _build_class_to_target(object_classes: np.ndarray) -> dict[int, int]:
    classes = sorted(np.unique(object_classes).tolist())
    return {int(c): i for i, c in enumerate(classes)}


def _add_fft_features(expanded: pd.DataFrame) -> pd.DataFrame:
    if len(expanded) == 0:
        expanded = expanded.copy()
        for col in ('fft_period_log', 'fft_peak_power', 'fft_periodicity', 'aperiodic_roughness', 'phase_sin', 'phase_cos'):
            expanded[col] = np.float32(0)
        return expanded

    snapshots = (
        expanded[['object_id', 'snap_bin', 'mjd_delta_obj', 'snap_bolo_flux']]
        .sort_values(['object_id', 'snap_bin', 'mjd_delta_obj'], kind='stable')
        .drop_duplicates(['object_id', 'snap_bin'], keep='first')
    )

    rows: list[dict[str, float | int]] = []
    # FFT is per ragged object time series; vectorizing would require padded interpolation for little gain.
    for object_id, snap in snapshots.groupby('object_id', sort=False):
        t = snap['mjd_delta_obj'].to_numpy(dtype=np.float64)
        y = snap['snap_bolo_flux'].to_numpy(dtype=np.float64)
        best_period = np.nan
        fft_period_log = 0.0
        fft_peak_power = 0.0
        fft_periodicity = 0.0
        aperiodic_roughness = 0.0

        span = float(t[-1] - t[0]) if len(t) else 0.0
        if len(t) >= 8 and span > 0 and float(np.nanvar(y)) > 1e-12:
            x_uniform = np.linspace(t[0], t[-1], FFT_N, dtype=np.float64)
            y_uniform = np.interp(x_uniform, t, y)
            y_uniform = y_uniform - y_uniform.mean()

            windowed = y_uniform * np.hanning(FFT_N)
            spectrum = np.fft.rfft(windowed)
            power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag)[1:]
            freqs = np.fft.rfftfreq(FFT_N, d=span / (FFT_N - 1))[1:]
            periods = 1.0 / freqs
            valid = (periods >= 0.2) & (periods <= min(200.0, 0.9 * span)) & (power > 0)

            total_power = float(power.sum())
            if valid.any() and total_power > 0:
                power_valid = power[valid]
                periods_valid = periods[valid]
                peak_idx = int(np.argmax(power_valid))
                peak_power = float(power_valid[peak_idx])
                best_period = float(periods_valid[peak_idx])
                fft_period_log = float(np.log1p(best_period))
                fft_peak_power = float(np.clip(peak_power / total_power, 0.0, 1.0))

                p = power_valid / power_valid.sum()
                if len(p) > 1:
                    entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
                    fft_periodicity = float(np.clip(1.0 - entropy, 0.0, 1.0))

                rough_num = float(np.median(np.abs(np.diff(y_uniform))))
                rough_den = float(np.median(np.abs(y_uniform - np.median(y_uniform))) + 1e-6)
                aperiodic_roughness = float(np.clip(rough_num / rough_den, 0.0, 10.0))

        rows.append({
            'object_id': object_id,
            'fft_period_log': fft_period_log,
            'fft_peak_power': fft_peak_power,
            'fft_periodicity': fft_periodicity,
            'aperiodic_roughness': aperiodic_roughness,
            'best_period': best_period,
        })

    # Merge only the 4 fft FEATURE_COLS onto the 27M-row frame. `best_period` is
    # intentionally dropped here (not carried): phase folds on the true catalog
    # `period`, not the FFT estimate, so broadcasting best_period would add a dead
    # float64 27M-row column to the merge copy for nothing. The merge reassigns
    # `expanded`, freeing the pre-merge frame.
    fft_features = pd.DataFrame(rows).drop(columns=['best_period'])
    expanded = expanded.merge(fft_features, on='object_id', how='left', sort=False)

    # Phase folding on the TRUE catalog `period` (100% populated, the real
    # physical period) instead of the FFT-estimated `best_period`. Folding by the
    # true period collapses all observed cycles into a single clean folded curve,
    # directly exposing the folded morphology (eclipse-dip shape, RR-Lyrae
    # sawtooth asymmetry, amplitude) that separates the 7 periodic classes.
    # Guard with a finite/positive check; fallback to phase=0 (sin=0, cos=0) so
    # PAD-convention parity with the previous estimated-phase code is preserved.
    # Memory-lean phase fold. The previous code stacked ~6 full-length float64
    # (27M-row) temporaries (mjd/period, %1, *2pi, sin, cos, two np.where), adding
    # ~1-1.5 GB transient on top of the ~14.5 GB build -> Kaggle OOM. Here a SINGLE
    # float64 buffer `ph` is reused for the whole division -> mod1 -> *2pi -> cos
    # chain (sin reads it before cos overwrites it in place), and the invalid-period
    # fallback uses in-place boolean masking instead of two full np.where allocs.
    #
    # The division/mod-1 MUST stay float64: mjd_delta/period can reach ~1e4 (long
    # span, short period), and `mod 1.0` of a large float32 keeps only ~3 fractional
    # digits -> ~1e-3 phase error. In float64 the fractional part is exact to <1e-7,
    # so the stored float32 sin/cos match a pure-float64 reference to <1e-5.
    period = expanded['period'].to_numpy(dtype=np.float64) if 'period' in expanded.columns \
        else np.full(len(expanded), np.nan, dtype=np.float64)
    valid_period = np.isfinite(period) & (period > 0)  # 27M-row bool (~27MB) -> fine

    # --- TRUE-PERIOD FEATURE INJECTION ---
    # Replace the VALUE of `fft_period_log` with the log1p of the TRUE catalog
    # period (100% populated, median ~0.35d) instead of the NOISY FFT estimate.
    # The 7 classes have characteristic period ranges (EW ~0.2-0.5d, RR Lyrae
    # ~0.2-1d, LPV ~10-1000d), so the true period is one of the most
    # class-discriminative quantities available; the FFT estimate (best_period)
    # is frequently a NaN/0 fallback for exactly the hard minority objects.
    # Match the existing transform: the FFT path used float(np.log1p(best_period))
    # at the per-object peak, so we use log1p here too. log1p (vs log) handles
    # period->0 gracefully and compresses the ~0.19..540d dynamic range for the
    # per-timestep LayerNorm. Where the true period is invalid (rare; should be
    # ~never given 100% population) we KEEP the existing FFT estimate as fallback.
    # fft_peak_power / fft_periodicity are NOT touched (they encode periodicity
    # strength/quality, still useful). Cast to float32 -> the clean/cast pass
    # downstream reads it as float32 anyway, so no extra width is added.
    true_period_log = np.log1p(period).astype(np.float32)  # 27M-row float32 (~108MB)
    fft_period_log_vals = expanded['fft_period_log'].to_numpy(dtype=np.float32)
    np.copyto(fft_period_log_vals, true_period_log, where=valid_period)
    expanded['fft_period_log'] = fft_period_log_vals
    del true_period_log, fft_period_log_vals

    mjd_delta = expanded['mjd_delta_obj'].to_numpy(dtype=np.float64)
    ph = np.divide(mjd_delta, period, dtype=np.float64)  # one reused float64 buffer
    del mjd_delta, period
    # Neutralise invalid-period rows (nan/inf) before sin/cos; masked to 0 below anyway.
    ph[~valid_period] = 0.0
    np.mod(ph, 1.0, out=ph)
    np.multiply(ph, 2.0 * np.pi, out=ph)

    # Store as float32 (sequences tensor is float32 downstream; f64->f32 is exact
    # enough, verified < 1e-5 vs a float64 reference).
    phase_sin = np.sin(ph).astype(np.float32)     # sin reads ph...
    phase_cos = np.cos(ph, out=ph).astype(np.float32)  # ...then cos overwrites ph in place
    del ph
    # In-place fallback masking (no full-array np.where allocation).
    phase_sin[~valid_period] = np.float32(0.0)
    phase_cos[~valid_period] = np.float32(0.0)
    expanded['phase_sin'] = phase_sin
    expanded['phase_cos'] = phase_cos
    # Drop the per-event period column + phase temporaries BEFORE the downstream
    # 27M-row sort so they don't persist to the build's peak.
    del valid_period, phase_sin, phase_cos
    if 'period' in expanded.columns:
        expanded.drop(columns=['period'], inplace=True)
    return expanded


def build_dataset(
    df: pd.DataFrame,
    class_to_target: dict[int, int] | None = None,
) -> dict:
    expanded = _expand_lightcurves(df)

    if class_to_target is None:
        class_to_target = _build_class_to_target(expanded['object_class'].unique())
    target_to_class = {int(t): int(c) for c, t in class_to_target.items()}

    n_features = len(FEATURE_COLS)

    # Drop classes not in the mapping (unseen at train time).
    expanded = expanded[expanded['object_class'].isin(class_to_target.keys())].copy()
    if len(expanded) == 0:
        events = pd.DataFrame(columns=['object_id', 'object_class', 'mjd', *FEATURE_COLS])
    else:
        expanded = expanded.sort_values(
            ['object_id', 'mjd'], kind='stable'
        ).reset_index(drop=True)
        expanded = _safe_scale_flux(expanded)

        first_mjd = expanded.groupby('object_id', sort=False)['mjd'].transform('min')
        expanded['mjd_delta_obj'] = expanded['mjd'] - first_mjd
        expanded['mjd_delta_log'] = np.log1p(expanded['mjd_delta_obj'].clip(lower=0))

        dt_prev = expanded.groupby('object_id', sort=False)['mjd'].diff().fillna(0).clip(lower=0)
        expanded['dt_prev_log'] = np.log1p(dt_prev)

        lgwave = expanded['lgwave'].to_numpy(dtype=np.float64)
        wave_z = (expanded['lgwave'] - np.median(lgwave)) / (lgwave.std() + 1e-6)
        expanded['flux_log'] = np.sign(expanded['flux_scaled']) * np.log1p(np.abs(expanded['flux_scaled']))
        expanded['chrom_flux'] = expanded['flux_log'] * (1.0 + 0.15 * wave_z) + 0.05 * wave_z

        expanded['snap_bin'] = np.floor(expanded['mjd_delta_obj'] / 0.05).astype(np.int64)
        snap_group = expanded.groupby(['object_id', 'snap_bin'], sort=False)
        expanded['snap_bolo_flux'] = snap_group['flux_log'].transform('mean')
        expanded['snap_chroma_flux'] = snap_group['chrom_flux'].transform('mean')
        expanded['snap_nbands'] = ((snap_group['passband'].transform('nunique') - 1) / 5).clip(0, 1)
        expanded['snap_resid'] = expanded['chrom_flux'] - expanded['snap_chroma_flux']

        expanded = _add_fft_features(expanded)
        # Clean the 15 feature cols and cast them to float32 IN THE SAME PASS. They
        # are consumed as float32 downstream (features_2d = ...to_numpy(np.float32)),
        # so f64->f32 here is byte-identical to the final tensor -- but halving these
        # columns' width before the 27M-row sort frees several GB of peak RAM (the
        # sort's copy of the wide frame was the build's peak hotspot).
        feat_cols = list(FEATURE_COLS)
        clean = expanded.loc[:, feat_cols].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
        # Assign per column so each column actually adopts float32 (a block
        # `.loc[:, cols] = ...` would silently upcast back to the existing float64).
        for c in feat_cols:
            expanded[c] = clean[c]
        del clean
        # Drop the ~unused wide intermediate columns IN PLACE before the sort, so the
        # wide frame is freed before sort_values allocates its copy. Keep only what
        # the dense/windowing outputs read below. This also lets us sort ONCE (the
        # old code sorted twice -- a second full-frame copy of already-sorted data).
        needed_cols = feat_cols + ['object_id', 'mjd', 'object_class']
        drop_cols = [c for c in expanded.columns if c not in needed_cols]
        if drop_cols:
            expanded.drop(columns=drop_cols, inplace=True)
        events = expanded.sort_values(['object_id', 'mjd'], kind='stable').reset_index(drop=True)
        del expanded

    # `events` is already sorted by ['object_id', 'mjd'] in both branches (the empty
    # branch has no rows), so the previously-redundant second sort is removed.

    if len(events) == 0:
        sequences_arr = np.zeros((0, PAD_LENGTH, n_features), dtype=np.float32)
        lengths_arr = np.zeros(0, dtype=np.int64)
        labels_arr = np.zeros(0, dtype=np.int64)
        event_sequences: list[np.ndarray] = []
        event_lengths_arr = np.zeros(0, dtype=np.int64)
    else:
        # Full (untruncated) per-event feature matrix in sorted (object_id, mjd)
        # order. `events` is contiguous by object so we can slice per object from
        # group offsets without materialising a second large copy.
        full_features_2d = events.loc[:, list(FEATURE_COLS)].to_numpy(dtype=np.float32)

        # Full per-object event counts (can exceed PAD_LENGTH), preserving the
        # sorted-object_id ordering used for the dense outputs below.
        full_oids, full_first_idx, full_counts = np.unique(
            events['object_id'].to_numpy(), return_index=True, return_counts=True
        )
        # np.unique returns groups sorted by object_id; offsets are the cumulative
        # group starts in that same order.
        full_offsets = np.concatenate(([0], np.cumsum(full_counts)[:-1]))
        event_lengths_arr = full_counts.astype(np.int64)
        # Per-object slices into the shared full feature matrix. Each slice is a
        # view's copy ([n_i, F] float32) so train.py can window them freely.
        event_sequences = [
            full_features_2d[off:off + cnt]
            for off, cnt in zip(full_offsets.tolist(), full_counts.tolist())
        ]

        # Position within each object_id group; truncate to PAD_LENGTH.
        positions = events.groupby('object_id', sort=False).cumcount().to_numpy()
        keep = positions < PAD_LENGTH
        events = events.loc[keep].reset_index(drop=True)
        positions = positions[keep]

        # Map each row to its dense object index (0..N-1) in sorted-object_id order.
        unique_oids, obj_idx = np.unique(events['object_id'].to_numpy(), return_inverse=True)
        n_objects = len(unique_oids)

        lengths_arr = np.bincount(obj_idx, minlength=n_objects).astype(np.int64)

        sequences_arr = np.zeros((n_objects, PAD_LENGTH, n_features), dtype=np.float32)
        features_2d = events.loc[:, list(FEATURE_COLS)].to_numpy(dtype=np.float32)
        sequences_arr[obj_idx, positions] = features_2d

        # First row of each object holds the (constant) object_class for that object.
        first_row_idx = np.concatenate(([0], np.cumsum(lengths_arr)[:-1]))
        class_per_obj = events['object_class'].to_numpy()[first_row_idx]
        labels_arr = np.fromiter(
            (class_to_target[int(c)] for c in class_per_obj),
            dtype=np.int64, count=n_objects,
        )

    positions_axis = np.arange(PAD_LENGTH)
    padding_mask = positions_axis[None, :] >= lengths_arr[:, None]
    padding_mask = padding_mask.astype(np.bool_)

    return {
        'sequences': sequences_arr,
        'padding_mask': padding_mask,
        'labels': labels_arr,
        'event_sequences': event_sequences,
        'event_lengths': event_lengths_arr,
        'class_to_target': class_to_target,
        'target_to_class': target_to_class,
        'feature_cols': list(FEATURE_COLS),
    }
