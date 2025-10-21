"""Generate PCA embeddings for the node feature table."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import List
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def compute_pca_embeddings(node_df: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """Return PCA components for the numeric node features."""
    # Keep numeric columns other than the identifiers/label.
    feature_cols: List[str] = []
    for col in node_df.columns:
        if col == 'ip' or col == 'attack_ratio':
            continue
        if pd.api.types.is_numeric_dtype(node_df[col]):
            feature_cols.append(col)

    # Standardise before PCA so each feature contributes equally.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(node_df[feature_cols])

    pca = PCA(n_components=n_components)
    pca_components = pca.fit_transform(scaled_features)

    # Assemble output with the original identifiers.
    embed_df = node_df[['ip', 'attack_ratio']].copy()
    for i in range(n_components):
        col_name = f'pca_{"xy"[i]}' if n_components <= 2 else f'pca_{i+1}'
        embed_df[col_name] = pca_components[:, i]
    return embed_df

def main(argv: list[str] | None = None) -> None:
    """Entry point for the PCA embedding CLI.

    Parameters
    ----------
    argv : list[str], optional
        Command line arguments provided by the user.  When ``None``
        (the default) arguments are obtained from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Compute PCA node embeddings")
    parser.add_argument(
        "--node-path",
        type=Path,
        required=True,
        help="Path to the node features Parquet file (with an 'ip' column)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the CSV file containing node embeddings will be written",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=2,
        help="Number of principal components to compute (default: 2)",
    )
    args = parser.parse_args(argv)

    print(f"Loading node features from {args.node_path} ...")
    node_df = pd.read_parquet(args.node_path)
    print(f"Loaded {len(node_df):,} nodes with {len(node_df.columns)-1} feature columns")

    print(f"Computing {args.components} principal components ...")
    embed_df = compute_pca_embeddings(node_df, n_components=args.components)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    embed_path = output_dir / 'unsw_nb15_node_embeddings.csv'
    embed_df.to_csv(embed_path, index=False)
    print(f"Wrote node embeddings to {embed_path}")

if __name__ == '__main__':
    main()
