"""
Unsupervised graph autoencoder for anomaly detection
===================================================

This script trains a graph autoencoder (GAE) using a two‑layer
Graph Convolutional Network (GCN) encoder.  The model learns to
reconstruct the adjacency matrix of the UNSW‑NB15 graph in an
unsupervised manner.  After training, node‑level anomaly scores
are computed by measuring the reconstruction error for each node.
The scores are then evaluated against the binary attack labels to
produce a ROC‑AUC metric.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.nn import GAE, GCNConv
from typing import Tuple
from .config import load_project_config, get_nested
from .train_gnn import build_pyg_data  # reuse data builder
matplotlib.use("Agg")
class GCNEncoder(nn.Module):
    """Two‑layer GCN encoder for graph autoencoding.

    The encoder maps node features to a latent embedding space using
    stacked GCN layers.  The latent representation is used by the
    decoder inside the GAE to reconstruct the graph structure.

    Parameters
    ----------
    in_channels : int
        Dimensionality of input node features.
    hidden_channels : int
        Number of hidden units in the first GCN layer and latent
        dimension size.
    """
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

def train_gae(
    data: Data,
    hidden_dim: int = 32,
    epochs: int = 200,
    lr: float = 0.01,
) -> float:
    """Train a GAE and compute node anomaly scores.

    Parameters
    ----------
    data : Data
        Graph data containing node features, edge indices and labels.
    hidden_dim : int, optional
        Size of the latent space.  Default is 32.
    epochs : int, optional
        Number of training epochs.  Default is 200.
    lr : float, optional
        Learning rate for the optimiser.  Default is 0.01.

    Returns
    -------
    Tuple[float, np.ndarray, np.ndarray]
        A tuple containing the ROC‑AUC score, the per‑node anomaly
        scores (reconstruction errors) and the binary attack labels.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    num_features = data.num_features
    encoder = GCNEncoder(num_features, hidden_dim)
    model = GAE(encoder).to(device)
    optimiser = Adam(model.parameters(), lr=lr)

    # Build the ground truth adjacency matrix for reconstruction error
    num_nodes = data.num_nodes
    # Dense adjacency matrix (sparse may be more memory efficient but dense
    # is acceptable for medium‑sized graphs).  Use float for easier
    # difference computation later.
    adj_true = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
    adj_true[data.edge_index[0], data.edge_index[1]] = 1.0
    # Make the adjacency symmetric to model undirected relationships
    adj_true = adj_true + adj_true.t()
    adj_true.clamp_(0, 1)

    # Training loop
    for epoch in range(epochs):
        model.train()
        optimiser.zero_grad()
        z = model.encode(data.x, data.edge_index)
        loss = model.recon_loss(z, data.edge_index)
        loss.backward()
        optimiser.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} – reconstruction loss: {loss.item():.4f}")

    # Compute reconstruction probabilities for all node pairs
    model.eval()
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index)
        # `model.decoder.forward_all(z)` returns a dense adjacency matrix
        adj_pred = model.decoder.forward_all(z)
    # Compute per‑node reconstruction error as the L2 norm of the
    # difference between predicted and true adjacency rows
    # Note: we mask self‑connections to zero so they do not contribute
    eye = torch.eye(num_nodes, device=device)
    adj_true_no_self = adj_true * (1 - eye)
    adj_pred_no_self = adj_pred * (1 - eye)
    error_matrix = (adj_pred_no_self - adj_true_no_self).pow(2)
    node_error = error_matrix.sum(dim=1).cpu().numpy()
    # Higher error indicates potential anomaly
    labels = data.y.cpu().numpy()
    auc = roc_auc_score(labels, node_error)
    # Return scores and labels for further evaluation
    return auc, node_error, labels

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a graph autoencoder for unsupervised anomaly detection and save results")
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
        default="gae",
        help="Section key in the model hyperparameter YAML to use (default: gae)",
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
        help="Optional path to PCA embeddings (pca_x, pca_y)",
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
        help="Latent dimension size (overrides config)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate for the optimiser (overrides config)",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable feature standardisation before model training",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save evaluation metrics and plots (overrides config)",
    )
    args = parser.parse_args(argv)

    project_cfg, model_cfg = load_project_config(args.config, args.model_config)
    gae_cfg = model_cfg.get(args.model_key, {})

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
        gae_cfg.get("hidden_dim", get_nested(project_cfg, ("model", "hidden_dim"), 32))
    )
    epochs = args.epochs if args.epochs is not None else int(
        gae_cfg.get("epochs", get_nested(project_cfg, ("training", "epochs"), 200))
    )
    learning_rate = args.learning_rate if args.learning_rate is not None else float(
        gae_cfg.get("lr", get_nested(project_cfg, ("training", "learning_rate"), 1e-2))
    )

    output_root = Path(get_nested(project_cfg, ("output", "results_dir"), "results"))
    output_dir = Path(args.output_dir) if args.output_dir else output_root / args.model_key
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading node features from {node_path} ...")
    node_df = pd.read_parquet(node_path)
    print(f"Loading edge features from {edge_path} ...")
    edge_df = pd.read_parquet(edge_path)

    # Merge embeddings if provided
    if embed_path and embed_path.exists():
        print(f"Loading embeddings from {embed_path} ...")
        embed_df = pd.read_csv(embed_path)
        node_df = node_df.merge(embed_df, on='ip', how='left')
        if 'attack_ratio_x' in node_df.columns:
            node_df['attack_ratio'] = node_df.pop('attack_ratio_x')
            if 'attack_ratio_y' in node_df.columns:
                node_df.pop('attack_ratio_y')
        elif 'attack_ratio' not in node_df.columns and 'attack_ratio_y' in node_df.columns:
            node_df['attack_ratio'] = node_df.pop('attack_ratio_y')
        for coord in ['pca_x', 'pca_y']:
            if coord not in node_df.columns:
                node_df[coord] = 0.0
            else:
                node_df[coord] = node_df[coord].fillna(0.0)

    # Select features: all numeric columns except ip and attack_ratio
    feature_cols = tuple(
        col for col in node_df.columns
        if col not in ('ip', 'attack_ratio') and pd.api.types.is_numeric_dtype(node_df[col])
    )
    # Build PyG data
    data = build_pyg_data(node_df, edge_df, feature_cols, scale_features=not args.no_scale)
    auc, scores, labels = train_gae(data, hidden_dim=hidden_dim, epochs=epochs, lr=learning_rate)
    print(f"Unsupervised GAE anomaly ROC‑AUC: {auc:.3f}")

    # Save metrics JSON (update existing metrics file if necessary)
    import json
    from sklearn.metrics import roc_curve, f1_score
    metrics_path = output_dir / 'metrics.json'
    metrics = {'gae_auc': float(auc)}
    # Compute F1 using threshold = median of scores (adaptive threshold)
    threshold = float(np.median(scores))
    f1 = f1_score(labels, (scores >= threshold).astype(int))
    metrics['gae_f1'] = float(f1)
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text())
        existing.update(metrics)
        metrics = existing
    with metrics_path.open('w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(labels, scores)
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(fpr, tpr, label=f"GAE (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve – GAE')
    plt.legend()
    plt.tight_layout()
    roc_path = output_dir / 'roc_curve.png'
    plt.savefig(roc_path)
    plt.close()
    print(f"Saved ROC curve to {roc_path}")

    # Latent space visualisation via PCA on node features
    from sklearn.decomposition import PCA
    X = data.x.cpu().numpy()
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    colors = np.array(['blue', 'red'])[labels]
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
