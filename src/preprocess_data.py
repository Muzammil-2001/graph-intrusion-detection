"""
Data preprocessing for UNSW‑NB15
================================

This module provides functions to load the UNSW‑NB15 network flow
dataset, clean up categorical and numeric fields, handle missing
values and normalise the features.  The processed table is written
to a Parquet file .

Usage from the command line::

    python -m src.preprocess_data --data-dir data/raw --output-dir data/processed

The script expects the following files in ``data_dir``:

* ``NUSW-NB15_features.csv`` : column names and meta data.
* ``UNSW-NB15_1.csv`` through ``UNSW-NB15_4.csv`` : the data splits.

The resulting scaled table will be written to
``<output-dir>/unsw_nb15_scaled_features.parquet``.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, RobustScaler
from .config import load_project_config, get_nested


def load_unsw_parts(data_dir: Path) -> pd.DataFrame:
    """Load and concatenate the UNSW‑NB15 CSV splits into a single dataframe.

    Parameters
    ----------
    data_dir : Path
       
    Returns
    -------
    pd.DataFrame
        Combined dataframe with all flow records and appropriately
        assigned column headers.
    """
    # load the feature list which contains the column names.  
    features_path = data_dir / 'NUSW-NB15_features.csv'
    features_df = pd.read_csv(features_path, encoding='latin-1')
    column_names = features_df['Name'].tolist()

    # concatenate into a single dataframe
    parts: list[pd.DataFrame] = []
    for part in range(1,5):
        part_file = data_dir / f'UNSW-NB15_{part}.csv'
        part_df = pd.read_csv(part_file, header=None, names=column_names, low_memory=False)
        parts.append(part_df)
    raw_df = pd.concat(parts, ignore_index=True)
    return raw_df


def preprocess_unsw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean, encode and robustly scale the UNSW‑NB15 dataset.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Combined UNSW‑NB15 dataframe

    Returns
    -------
    pd.DataFrame
        Scaled feature matrix with the ``Label`` column preserved.
    """
    df = raw_df.copy()
    X = df.drop(columns=['Label', 'attack_cat'], errors='ignore')
    y = df['Label'].copy()

    # convert to numeric
    for col in ['sport', 'dsport', 'ct_ftp_cmd']:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

    # Identify categorical columns to encode. 
    categorical_cols = X.select_dtypes(include='object').columns.tolist()
    label_encoders: Dict[str, LabelEncoder] = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Impute missing numeric values with the column median. 
    for col in X.columns:
        if X[col].isna().any():
            median = X[col].median()
            X[col] = X[col].fillna(median)

    # Perform robust scaling.
    scaler = RobustScaler()
    X_scaled_values = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_values, columns=X.columns)
    X_scaled['Label'] = y.values
    return X_scaled


def main(argv: list[str] | None = None) -> None:
    """
    This function parses command line arguments specifying the input
    directory and the output directory, then runs the preprocessing
    pipeline and writes the scaled features to disk.
    """
    parser = argparse.ArgumentParser(description="Preprocess UNSW‑NB15 network flow data")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the project configuration YAML (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing raw UNSW‑NB15 CSV files ",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where processed Parquet files will be stored ",
    )
    args = parser.parse_args(argv)

    project_cfg, _ = load_project_config(args.config, None)
    data_dir = Path(args.data_dir) if args.data_dir else Path(get_nested(project_cfg, ("data", "raw_dir"), "data/raw"))
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(get_nested(project_cfg, ("data", "processed_dir"), "data/processed"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load, preprocess and save
    raw_df = load_unsw_parts(data_dir)
    print(f"Loaded {len(raw_df):,} flow records")
    print("Preprocessing and scaling features ...")
    scaled_df = preprocess_unsw(raw_df)
    scaled_filename = get_nested(project_cfg, ("files", "scaled_features"), "unsw_nb15_scaled_features.parquet")
    scaled_path = output_dir / scaled_filename
    scaled_df.to_parquet(scaled_path, index=False)
    print(f"Wrote scaled features to {scaled_path}")

if __name__ == '__main__':
    main()
