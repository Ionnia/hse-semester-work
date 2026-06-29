from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

#
# Функции для загрузки датасетов -> на выходе получаем ( [B x L x C], [B] )
#
def _read_dataframe(data: Path | str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()

    path = Path(data)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)

    return pd.read_csv(path)


def _safe_scale_flux(df: pd.DataFrame) -> pd.DataFrame:
    flux_stats = df.groupby(['object_id', 'passband'])['flux'].agg(['mean', 'std'])
    df = df.join(flux_stats, on=['object_id', 'passband'])

    std = df['std'].replace(0, np.nan)
    df['flux_scaled'] = (df['flux'] - df['mean']) / std
    df['flux_err_scaled'] = df['flux_err'] / std
    df[['flux_scaled', 'flux_err_scaled']] = df[['flux_scaled', 'flux_err_scaled']].fillna(0)
    df.drop(['mean', 'std'], axis=1, inplace=True)

    return df


def load_antares(df: Path | str | pd.DataFrame):   
    antares_df = _read_dataframe(df)
    antares_df.drop('Unnamed: 0', axis=1, inplace=True, errors='ignore')

    antares_df['mjd_delta'] = antares_df.groupby(['object_id', 'passband'])['mjd'].transform(lambda x: x - x.iloc[0]);

    antares_df = _safe_scale_flux(antares_df)

    # Готовим классы
    sn_ia_types = ['SN Ia', 'SN Ia-91T', 'SN Ia-pec', 'SN Iax', 'SN Ia-91bg', 'SN Ia-CSM']

    antares_df['target'] = antares_df['obj_type'].isin(sn_ia_types).astype(int)

    PASSBAND_WAVELENGTH = {0: 477, 1: 638} 

    antares_df['lgwave'] = np.log(antares_df['passband'].map(PASSBAND_WAVELENGTH))
    FEATURE_COLS = ['mjd_delta', 'lgwave', 'flux_scaled', 'flux_err_scaled']

    return (antares_df[FEATURE_COLS], antares_df['target'])


def load_data(path: Path | str | pd.DataFrame):
    lightcurves_df = _expand_starembed_dataframe(path)
    lightcurves_df = _add_target_column(lightcurves_df)
    lightcurves_df.sort_values(['object_id', 'passband', 'mjd'], inplace=True)
    lightcurves_df['mjd_delta'] = lightcurves_df.groupby(['object_id', 'passband'])['mjd'].transform(lambda x: x - x.iloc[0])
    lightcurves_df = _safe_scale_flux(lightcurves_df)

    FEATURE_COLS = ['mjd_delta', 'lgwave', 'flux_scaled', 'flux_err_scaled']

    return (lightcurves_df[FEATURE_COLS], lightcurves_df['target'])


def _expand_starembed_dataframe(data: Path | str | pd.DataFrame) -> pd.DataFrame:
    starembed_df = _read_dataframe(data)
    rows = []

    for _, row in starembed_df.iterrows():
        lightcurve = row['lightcurve']
        if lightcurve is None:
            continue

        lc_len = len(lightcurve['mjd'])
        object_id = row['object_id']
        object_class = row['object_class']

        for i in range(lc_len):
            rows.append({
                'object_id': object_id,
                'passband': lightcurve['passband'][i],
                'mjd': lightcurve['mjd'][i],
                'flux': lightcurve['flux'][i],
                'flux_err': lightcurve['flux_err'][i],
                'lgwave': lightcurve['lgwave'][i],
                'object_class': object_class,
            })

    return pd.DataFrame(rows)

# берутся уникальные object_class, сортируются по возрастанию, мапятся в 0..N-1
def _add_target_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    classes = sorted(df['object_class'].unique())
    class_to_target = {class_label: target for target, class_label in enumerate(classes)}
    df['target'] = df['object_class'].map(class_to_target).astype(np.int64)

    return df


class LightCurveDataset(Dataset):
    def __init__(self, sequences, masks, labels):
        self.sequences = torch.as_tensor(np.asarray(sequences), dtype=torch.float32)
        self.masks = torch.as_tensor(np.asarray(masks), dtype=torch.bool)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.sequences[i], self.masks[i], self.labels[i]


def create_padding_mask(lengths, max_length: int) -> np.ndarray:
    lengths = np.asarray(lengths)
    positions = np.arange(max_length)
    return positions[None, :] >= lengths[:, None]


def build_sequences(
    data: Path | str | pd.DataFrame,
    max_length: int = 512,
    feature_cols: tuple[str, ...] = ('mjd_delta', 'lgwave', 'flux_scaled', 'flux_err_scaled'),
):
    lightcurves_df = _read_dataframe(data)

    if 'lightcurve' in lightcurves_df.columns:
        expanded_df = _expand_starembed_dataframe(lightcurves_df)
        expanded_df = _add_target_column(expanded_df)
        expanded_df.sort_values(['object_id', 'passband', 'mjd'], inplace=True)
        expanded_df['mjd_delta'] = expanded_df.groupby(['object_id', 'passband'])['mjd'].transform(lambda x: x - x.iloc[0])
        expanded_df = _safe_scale_flux(expanded_df)
    else:
        raise Exception

    required_cols = {'object_id', 'object_class', 'target', *feature_cols}
    missing_cols = required_cols.difference(expanded_df.columns)
    if missing_cols:
        raise ValueError(f'Missing columns for sequence build: {sorted(missing_cols)}')

    sequences = []
    lengths = []
    targets = []
    object_classes = []

    for object_id, object_df in expanded_df.groupby('object_id', sort=False):
        sort_cols = ['mjd'] if 'mjd' in object_df.columns else None
        if sort_cols:
            object_df = object_df.sort_values(sort_cols)
        sequence = object_df.loc[:, feature_cols].to_numpy(dtype=np.float32)[:max_length]
        length = len(sequence)
        if length == 0:
            continue

        padded_sequence = np.zeros((max_length, len(feature_cols)), dtype=np.float32)
        padded_sequence[:length] = sequence

        sequences.append(padded_sequence)
        lengths.append(length)
        targets.append(object_df['target'].iloc[0])
        object_classes.append(object_df['object_class'].iloc[0])

    targets = np.asarray(targets, dtype=np.int64)
    object_classes = np.asarray(object_classes)
    target_to_class = {
        int(target): object_classes[targets == target][0]
        for target in sorted(np.unique(targets))
    }
    class_to_target = {class_label: target for target, class_label in target_to_class.items()}
    masks = create_padding_mask(lengths, max_length=max_length)

    return {
        'sequences': np.asarray(sequences, dtype=np.float32),
        'masks': masks,
        'labels': targets,
        'lengths': np.asarray(lengths, dtype=np.int64),
        'class_to_target': class_to_target,
        'target_to_class': target_to_class,
        'feature_cols': list(feature_cols),
    }


def make_lightcurve_dataset(
    data: Path | str | pd.DataFrame,
    max_length: int = 512,
    feature_cols: tuple[str, ...] = ('mjd_delta', 'lgwave', 'flux_scaled', 'flux_err_scaled'),
):
    dataset_parts = build_sequences(
        data=data,
        max_length=max_length,
        feature_cols=feature_cols,
    )
    dataset_parts['dataset'] = LightCurveDataset(
        dataset_parts['sequences'],
        dataset_parts['masks'],
        dataset_parts['labels'],
    )

    return dataset_parts
