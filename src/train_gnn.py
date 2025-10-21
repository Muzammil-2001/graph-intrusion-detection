"""
Graph neural network training script
===================================

This module trains a GraphSAGE node classifier on the aggregated
UNSW‑NB15 network data.  It constructs a PyTorch Geometric `Data`
object from the node and edge feature tables, splits the nodes into
training, validation and test subsets and trains the model.  After
training, the script reports the ROC‑AUC on the test set.

Usage from the command line::

    python -m src.train_gnn \
        --node-path data/processed/unsw_nb15_node_features.parquet \
        --edge-path data/processed/unsw_nb15_edge_features.parquet \
        --embed-path data/processed/unsw_nb15_node_embeddings.csv

Embeddings are optional; if provided they will be concatenated to
the node features.  When not provided the model will train on the
aggregated statistics alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from torch_geometric.data import Data

from .config import load_project_config, get_nested
from .models import GraphSAGEClassifier
matplotlib.use("Agg")

def build_pyg_data(
    node_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    feature_cols: Tuple[str, ...],
    label_col: str = 'attack_ratio',
    scale_features: bool = True,
    eps: float = 1e-6,
) -> Data:
    """Create a PyTorch Geometric ``Data`` object from node and edge tables.

    Parameters
    ----------
    node_df : pd.DataFrame
        Node feature table containing an ``ip`` column and numeric
        feature columns as specified in ``feature_cols``.
    edge_df : pd.DataFrame
        Edge feature table containing ``srcip`` and ``dstip`` columns.
    feature_cols : tuple of str
        Names of columns in ``node_df`` to be used as input features.
    label_col : str, optional
        Name of the column to derive binary labels from.  The label
        values are thresholded at zero: nodes with ``label_col > 0``
        are assigned class 1, otherwise class 0.  Default is
        ``'attack_ratio'``.
    scale_features : bool, optional
        When ``True`` (default) node features are standardised
        column-wise to zero mean and unit variance.  This often aids
        optimisation for GNNs by bringing heterogeneous statistics
        (counts, ratios, throughputs) onto a comparable scale.
    eps : float, optional
        Numerical stability constant added when dividing by the
        feature standard deviation.  Default is ``1e-6``.

    Returns
    -------
    Data
        A PyTorch Geometric ``Data`` instance with node features
        ``x``, edge list ``edge_index`` and target labels ``y``.
    """
    # Create a mapping from IP strings to consecutive integer node
    # identifiers.  This is used both for constructing the feature
    # matrix and for translating source/destination IPs into edge
    # indices.
    ip_list = node_df['ip'].tolist()
    ip_to_idx: Dict[str, int] = {ip: i for i, ip in enumerate(ip_list)}

    # Build the node feature tensor.  We cast all features to
    # float32 for compatibility with PyTorch.  Missing values have
    # been imputed during preprocessing.  Optionally standardise
    # columns so heterogeneous statistics share a comparable scale.
    feature_matrix = node_df.loc[:, list(feature_cols)].astype('float32')
    if scale_features:
        means = feature_matrix.mean(axis=0)
        stds = feature_matrix.std(axis=0)
        stds = stds.mask(stds < eps, other=1.0)
        feature_matrix = (feature_matrix - means) / stds
    X = torch.tensor(feature_matrix.to_numpy(), dtype=torch.float32)

    # Construct the label tensor.  We assign a binary label per node
    # based on whether the ``label_col`` value is greater than zero.
    if label_col not in node_df.columns:
        raise ValueError(f"Label column '{label_col}' not found in node dataframe")
    y = torch.tensor((node_df[label_col] > 0).astype(int).values, dtype=torch.long)

    # Build the edge index tensor.  Each row of the edge table
    # corresponds to a directed edge from ``srcip`` to ``dstip``.
    if 'srcip' not in edge_df.columns or 'dstip' not in edge_df.columns:
        raise ValueError("Edge dataframe must contain 'srcip' and 'dstip' columns")
    # Map IP addresses to node indices and drop edges referencing
    # unknown IPs (which should not occur if the datasets are
    # consistent).  The transpose converts from shape (num_edges, 2)
    # to (2, num_edges) as expected by PyG.
    src_indices = edge_df['srcip'].map(ip_to_idx)
    dst_indices = edge_df['dstip'].map(ip_to_idx)
    valid_mask = src_indices.notna() & dst_indices.notna()
    src = torch.tensor(src_indices[valid_mask].values, dtype=torch.long)
    dst = torch.tensor(dst_indices[valid_mask].values, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    # Assemble the Data object
    data = Data(x=X, edge_index=edge_index, y=y)
    return data

def train_gnn_model(
    data: Data,
    hidden_dim: int = 32,
    num_layers: int = 2,
    epochs: int = 100,
    dropout: float = 0.2,
    lr: float = 5e-3,
    random_state: int = 42,
    patience: int = 30,
) -> float:
    """Train a GraphSAGE classifier and return the test ROC‑AUC.

    The nodes are split into training, validation and test masks via
    stratified sampling on the target labels.  During training the
    model with the best validation AUC is retained and its
    performance on the test set is reported.

    Parameters
    ----------
    data : Data
        PyTorch Geometric data object containing node features,
        edge indices and labels.
    hidden_dim : int, optional
        Hidden dimension of the GraphSAGE layers, by default 32.
    num_layers : int, optional
        Number of GraphSAGE convolution layers, by default 2.
    epochs : int, optional
        Number of training epochs, by default 50.
    dropout : float, optional
        Dropout probability applied between GraphSAGE layers, by
        default 0.2.
    lr : float, optional
        Learning rate for the Adam optimiser, by default 5e-3.
    random_state : int, optional
        Random seed used for stratified splitting, by default 42.
    patience : int, optional
        Number of epochs without validation AUC improvement before
        early stopping.  Default is 30.

    Returns
    -------
    Tuple[float, np.ndarray, np.ndarray, np.ndarray]
        A tuple containing the test ROC‑AUC, the probability scores
        for the positive class on all nodes, the boolean test mask,
        and the true labels for all nodes.  These outputs can be used
        to compute additional metrics and plots outside of this
        function.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    # Build the model
    num_features = data.num_features
    num_classes = len(torch.unique(data.y))
    model = GraphSAGEClassifier(
        num_features,
        hidden_dim,
        num_classes,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimiser = Adam(model.parameters(), lr=lr)
    class_counts = torch.bincount(data.y.cpu(), minlength=num_classes).float()
    class_weights = class_counts.sum() / (class_counts * len(class_counts))
    class_weights = torch.where(torch.isfinite(class_weights), class_weights, torch.ones_like(class_weights))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # Create node indices for splitting.  We convert to numpy for
    # compatibility with scikit‑learn.  Stratified sampling ensures
    # both classes are represented in each split.
    indices = np.arange(data.num_nodes)
    y_np = data.y.cpu().numpy()
    train_idx, temp_idx, _, y_temp = train_test_split(
        indices, y_np, test_size=0.3, stratify=y_np, random_state=random_state
    )
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )
    # Create boolean masks for easy indexing inside PyTorch
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    best_val_auc = 0.0
    best_state: Dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        optimiser.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = loss_fn(logits[train_mask], data.y[train_mask])
        loss.backward()
        optimiser.step()

        # Validation
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            # Probabilities for the positive class (class 1)
            proba = logits.softmax(dim=1)[:, 1].cpu().numpy()
            val_auc = roc_auc_score(data.y[val_mask].cpu().numpy(), proba[val_mask])
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = model.state_dict()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} – loss: {loss.item():.4f}, val AUC: {val_auc:.4f}")
        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs (no val improvement for {patience} steps).")
            break

    # Restore the best model and evaluate on the test set
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        proba = logits.softmax(dim=1)[:, 1].cpu().numpy()
        test_auc = roc_auc_score(data.y[test_mask].cpu().numpy(), proba[test_mask])
    # Return the test AUC along with predictions, mask and labels for further processing
    return test_auc, proba, test_mask.cpu().numpy(), data.y.cpu().numpy()

def main(argv: list[str] | None = None) -> None:
    """Command‑line interface for training the GNN.

    Parameters
    ----------
    argv : list[str], optional
        Command line arguments.  When ``None`` (the default) the
        arguments will be read from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Train a GraphSAGE node classifier on UNSW‑NB15 and save results")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the project configuration YAML (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model_params.yaml"),
        help="Path to the model hyperparameter YAML (default: configs/model_params.yaml)",
    )
    parser.add_argument(
        "--model-key",
        type=str,
        default="graphsage",
        help="Section key in the model hyperparameter YAML to use (default: graphsage)",
    )
    parser.add_argument(
        "--node-path",
        type=Path,
        default=None,
        help="Path to the node features Parquet file (overrides config)",
    )
    parser.add_argument(
        "--edge-path",
        type=Path,
        default=None,
        help="Path to the edge features Parquet file (overrides config)",
    )
    parser.add_argument(
        "--embed-path",
        type=Path,
        default=None,
        help="Optional path to a CSV file containing node embeddings (pca_x, pca_y)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Hidden dimension for the GraphSAGE layers (overrides config)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Number of GraphSAGE convolution layers (overrides config)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout probability applied between GraphSAGE layers (overrides config)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate for the optimiser (overrides config)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Early stopping patience in epochs (overrides config)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed for train/validation/test split (overrides config)",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable feature standardisation before GNN training",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save evaluation metrics and plots (overrides config)",
    )

    args = parser.parse_args(argv)

    project_cfg, model_cfg = load_project_config(args.config, args.model_config)
    gnn_cfg = model_cfg.get(args.model_key, {})
    processed_dir = Path(get_nested(project_cfg, ("data", "processed_dir"), "data/processed"))
    node_filename = get_nested(project_cfg, ("files", "node_features"), "unsw_nb15_node_features.parquet")
    edge_filename = get_nested(project_cfg, ("files", "edge_features"), "unsw_nb15_edge_features.parquet")
    embed_filename = get_nested(project_cfg, ("files", "node_embeddings"), "unsw_nb15_node_embeddings.csv")

    node_path = Path(args.node_path) if args.node_path else processed_dir / node_filename
    edge_path = Path(args.edge_path) if args.edge_path else processed_dir / edge_filename

    use_embeddings_cfg = bool(get_nested(project_cfg, ("model", "use_embeddings"), True))
    if args.embed_path is not None:
        embed_path = Path(args.embed_path)
    elif use_embeddings_cfg:
        embed_path = processed_dir / embed_filename
    else:
        embed_path = None
    if embed_path and not embed_path.exists():
        embed_path = None

    hidden_dim = args.hidden_dim if args.hidden_dim is not None else int(
        gnn_cfg.get("hidden_dim", get_nested(project_cfg, ("model", "hidden_dim"), 32))
    )
    num_layers = args.num_layers if args.num_layers is not None else int(
        gnn_cfg.get("num_layers", get_nested(project_cfg, ("model", "num_layers"), 2))
    )
    dropout = args.dropout if args.dropout is not None else float(
        gnn_cfg.get("dropout", get_nested(project_cfg, ("model", "dropout"), 0.2))
    )
    epochs = args.epochs if args.epochs is not None else int(
        gnn_cfg.get("epochs", get_nested(project_cfg, ("training", "epochs"), 150))
    )
    learning_rate = args.learning_rate if args.learning_rate is not None else float(
        gnn_cfg.get("lr", get_nested(project_cfg, ("training", "learning_rate"), 5e-3))
    )
    patience = args.patience if args.patience is not None else int(
        gnn_cfg.get("patience", get_nested(project_cfg, ("training", "patience"), 30))
    )
    random_state = args.random_state if args.random_state is not None else int(
        get_nested(project_cfg, ("preprocessing", "random_state"), 42)
    )

    output_root = Path(get_nested(project_cfg, ("output", "results_dir"), "results"))
    output_dir = Path(args.output_dir) if args.output_dir else output_root / args.model_key
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading node features from {node_path} ...")
    node_df = pd.read_parquet(node_path)
    print(f"Loading edge features from {edge_path} ...")
    edge_df = pd.read_parquet(edge_path)

    # Optionally merge PCA embeddings if supplied
    if embed_path and embed_path.exists():
        print(f"Loading embeddings from {embed_path} ...")
        embed_df = pd.read_csv(embed_path)
        # Some earlier pipelines may save duplicate attack_ratio columns
        # (e.g. attack_ratio_x, attack_ratio_y).  We prefer the
        # existing attack_ratio from node_df to avoid confusion.
        node_df = node_df.merge(embed_df, on='ip', how='left')
        if 'attack_ratio_x' in node_df.columns:
            node_df['attack_ratio'] = node_df.pop('attack_ratio_x')
            if 'attack_ratio_y' in node_df.columns:
                node_df.pop('attack_ratio_y')
        elif 'attack_ratio' not in node_df.columns and 'attack_ratio_y' in node_df.columns:
            node_df['attack_ratio'] = node_df.pop('attack_ratio_y')
        # Fill missing embedding coordinates with zeros for nodes
        # without an embedding.  This avoids NaNs in the feature
        # matrix.
        for coord in ['pca_x', 'pca_y']:
            if coord not in node_df.columns:
                node_df[coord] = 0.0
            else:
                node_df[coord] = node_df[coord].fillna(0.0)

    # Select feature columns: all numeric columns except the IP and
    # attack ratio.  If embeddings are present they will be included
    # automatically by this filter.
    feature_cols = tuple(
        col
        for col in node_df.columns
        if col not in ('ip', 'attack_ratio') and pd.api.types.is_numeric_dtype(node_df[col])
    )
    print(f"Using {len(feature_cols)} node features for training")
    if 'attack_ratio' in node_df.columns:
        label_counts = node_df['attack_ratio'].gt(0).value_counts().to_dict()
        print(f"Node class distribution (attack_ratio > 0): {label_counts}")

    # Build PyG data and train
    data = build_pyg_data(
        node_df,
        edge_df,
        feature_cols,
        label_col='attack_ratio',
        scale_features=not args.no_scale,
    )
    test_auc, proba, test_mask, true_labels = train_gnn_model(
        data,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        epochs=epochs,
        dropout=dropout,
        lr=learning_rate,
        patience=patience,
        random_state=random_state,
    )
    print(f"Test ROC‑AUC: {test_auc:.3f}")

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save metrics to JSON
    import json
    metrics = {
        'graphsage_auc': float(test_auc),
        'num_nodes': int(len(true_labels)),
    }
    with (output_dir / 'metrics.json').open('w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {output_dir / 'metrics.json'}")

    # Compute ROC curve using test nodes only
    from sklearn.metrics import roc_curve, f1_score
    fpr, tpr, _ = roc_curve(true_labels[test_mask], proba[test_mask])
    f1 = f1_score(true_labels[test_mask], (proba[test_mask] >= 0.5).astype(int))
    # Append F1 score to metrics file
    metrics['graphsage_f1'] = float(f1)
    with (output_dir / 'metrics.json').open('w') as f:
        json.dump(metrics, f, indent=2)

    # Plot ROC curve
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(fpr, tpr, label=f"GraphSAGE (AUC = {test_auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve – GraphSAGE')
    plt.legend()
    plt.tight_layout()
    roc_path = output_dir / 'roc_curve.png'
    plt.savefig(roc_path)
    plt.close()
    print(f"Saved ROC curve to {roc_path}")

    # Create a 2D latent space visualisation using PCA
    from sklearn.decomposition import PCA
    X = data.x.cpu().numpy()
    # Fit PCA on node features
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    # Colour nodes by label
    import numpy as np
    colors = np.array(['blue', 'red'])[true_labels]
    plt.figure(figsize=(6, 4))
    plt.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.6, s=8)
    plt.title('Latent Space Visualisation (PCA)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.tight_layout()
    latent_path = output_dir / 'latent_space_visualization.png'
    plt.savefig(latent_path)
    plt.close()
    print(f"Saved latent space visualisation to {latent_path}")

if __name__ == '__main__':
    main()
