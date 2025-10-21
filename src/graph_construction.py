"""Create edge and node feature tables from the scaled flow dataset."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable, List
import pandas as pd
from .config import load_project_config, get_nested

def build_edge_and_node_features(flow_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate flows into edge- and node-level summaries."""
    if 'srcip' not in flow_df.columns or 'dstip' not in flow_df.columns:
        raise ValueError("The input DataFrame must contain 'srcip' and 'dstip' columns.")
    if 'Label' not in flow_df.columns:
        raise ValueError("The input DataFrame must contain a 'Label' column.")

    # Average every numeric column except keys/label.
    exclude_cols: set[str] = {'srcip', 'dstip', 'Label'}
    numeric_cols: List[str] = [c for c in flow_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(flow_df[c])]

    # Edge summary: flow counts, attack ratio (mean label) and feature means.
    agg_dict = {
        'Label': ['count', 'mean'],
    }
    for col in numeric_cols:
        agg_dict[col] = 'mean'
    grouped = flow_df.groupby(['srcip', 'dstip']).agg(agg_dict)
    # Flatten multi‑level columns.  ``Label`` aggregations produce
    # ('Label','count') and ('Label','mean') which we rename.
    # Flatten the MultiIndex columns and prefix feature means with avg_.
    new_cols = []
    for col in grouped.columns:
        if isinstance(col, tuple):
            if col == ('Label', 'count'):
                new_cols.append('total_flows')
            elif col == ('Label', 'mean'):
                new_cols.append('attack_ratio')
            else:
                new_cols.append(f'avg_{col[0]}')
        else:
            new_cols.append(f'avg_{col}')
    grouped.columns = new_cols
    grouped = grouped.reset_index()
    edge_df = grouped

    # Outgoing (source) node features prefixed with src_/out_.
    src_agg = {
        'Label': ['count', 'mean'],
    }
    for col in numeric_cols:
        src_agg[col] = 'mean'
    src_grouped = flow_df.groupby('srcip').agg(src_agg)
    src_cols = []
    for col in src_grouped.columns:
        if isinstance(col, tuple):
            if col == ('Label', 'count'):
                src_cols.append('out_flows')
            elif col == ('Label', 'mean'):
                src_cols.append('out_attack_ratio')
            else:
                src_cols.append(f'avg_src_{col[0]}')
        else:
            src_cols.append(f'avg_src_{col}')
    src_grouped.columns = src_cols
    src_grouped = src_grouped.reset_index().rename(columns={'srcip': 'ip'})

    # Incoming (destination) node features prefixed with dst_/in_.
    dst_agg = {
        'Label': ['count', 'mean'],
    }
    for col in numeric_cols:
        dst_agg[col] = 'mean'
    dst_grouped = flow_df.groupby('dstip').agg(dst_agg)
    # Flatten destination aggregation columns.  Use similar logic to
    # the source flattening, adding an ``in_`` prefix for count and
    # mean over Label and ``avg_dst_`` for numeric columns.
    dst_cols = []
    for col in dst_grouped.columns:
        if isinstance(col, tuple):
            if col == ('Label', 'count'):
                dst_cols.append('in_flows')
            elif col == ('Label', 'mean'):
                dst_cols.append('in_attack_ratio')
            else:
                dst_cols.append(f'avg_dst_{col[0]}')
        else:
            dst_cols.append(f'avg_dst_{col}')
    dst_grouped.columns = dst_cols
    dst_grouped = dst_grouped.reset_index().rename(columns={'dstip': 'ip'})

    # Merge both roles per IP and average their attack ratios.
    node_df = pd.merge(src_grouped, dst_grouped, on='ip', how='outer')
    node_df.fillna(0.0, inplace=True)
    node_df['attack_ratio'] = (node_df.get('out_attack_ratio', 0) + node_df.get('in_attack_ratio', 0)) / 2.0

    return edge_df, node_df

def main(argv: list[str] | None = None) -> None:
    """
    Parameters
    ----------
    argv : list[str], optional
        Command line arguments provided by the user.  When ``None``
        (the default) arguments are obtained from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Build edge and node features from scaled flows")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the project configuration YAML (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--scaled-path",
        type=Path,
        default=None,
        help="Path to the robustly scaled flow features Parquet file (overrides config)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where the edge and node Parquet files will be saved (overrides config)",
    )
    args = parser.parse_args(argv)

    project_cfg, _ = load_project_config(args.config, None)
    processed_dir = Path(get_nested(project_cfg, ("data", "processed_dir"), "data/processed"))
    scaled_filename = get_nested(project_cfg, ("files", "scaled_features"), "unsw_nb15_scaled_features.parquet")
    scaled_path = Path(args.scaled_path) if args.scaled_path else processed_dir / scaled_filename
    output_dir = Path(args.output_dir) if args.output_dir else processed_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading scaled flows from {scaled_path} ...")
    flow_df = pd.read_parquet(scaled_path)
    print(f"Loaded {len(flow_df):,} flows")

    print("Aggregating edge and node features ...")
    edge_df, node_df = build_edge_and_node_features(flow_df)

    edge_filename = get_nested(project_cfg, ("files", "edge_features"), "unsw_nb15_edge_features.parquet")
    node_filename = get_nested(project_cfg, ("files", "node_features"), "unsw_nb15_node_features.parquet")
    edge_path = output_dir / edge_filename
    node_path = output_dir / node_filename
    edge_df.to_parquet(edge_path, index=False)
    node_df.to_parquet(node_path, index=False)
    print(f"Wrote edge features to {edge_path}")
    print(f"Wrote node features to {node_path}")

if __name__ == '__main__':
    main()
