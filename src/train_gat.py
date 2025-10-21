"""
Training script for Graph Attention Network
=========================================

This script trains a graph attention network (GAT) on the UNSW‑NB15
dataset.  It constructs a PyTorch Geometric data object from the
precomputed node and edge features, merges PCA embeddings if
provided, and performs node classification to detect malicious
behaviour.  The model selection is based on validation ROC‑AUC.
"""
from __future__ import annotations
import argparse
from pathlib import Path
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
from .gat_models import GATClassifier
from .train_gnn import build_pyg_data  # Reuse data builder from train_gnn
matplotlib.use("Agg")

def train_gat_model(
    data: Data,
    hidden_dim: int = 8,
    heads: tuple[int, int] = (8, 1),
    epochs: int = 120,
    lr: float = 0.005,
    random_state: int = 42,
    dropout: float = 0.6,
    patience: int = 40,
) -> float:
    """Train a GAT classifier and return the test ROC‑AUC.

    Parameters
    ----------
    data : Data
        Graph data object containing node features, edge indices and
        labels.
    hidden_dim : int, optional
        Hidden dimension per attention head.  Default is 8.
    heads : tuple[int, int], optional
        Number of heads in the first and second GAT layers.  Default is
        (8, 1).
    epochs : int, optional
        Number of training epochs.  Default is 100.
    lr : float, optional
        Learning rate for the Adam optimiser.  Default is 0.005.
    random_state : int, optional
        Random seed for reproducibility.  Default is 42.
    dropout : float, optional
        Dropout rate applied to input features and attention coefficients.
        Default is 0.6.
    patience : int, optional
        Early stopping patience measured in epochs without validation
        ROC-AUC improvement.  Default is 40.

    Returns
    -------
    Tuple[float, np.ndarray, np.ndarray, np.ndarray]
        A tuple containing the test ROC‑AUC, the probability scores
        for the positive class on all nodes, the boolean test mask,
        and the true labels.  These outputs can be used by the
        caller to compute additional metrics and plots.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    num_features = data.num_features
    num_classes = len(torch.unique(data.y))
    model = GATClassifier(num_features, hidden_dim, num_classes, heads=heads, dropout=dropout).to(device)
    optimiser = Adam(model.parameters(), lr=lr)
    class_counts = torch.bincount(data.y.cpu(), minlength=num_classes).float()
    class_weights = class_counts.sum() / (class_counts * len(class_counts))
    class_weights = torch.where(torch.isfinite(class_weights), class_weights, torch.ones_like(class_weights))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # Stratified node splitting
    indices = np.arange(data.num_nodes)
    y_np = data.y.cpu().numpy()
    train_idx, temp_idx, _, y_temp = train_test_split(
        indices, y_np, test_size=0.3, stratify=y_np, random_state=random_state
    )
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    best_val_auc = 0.0
    best_state = None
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
            proba = logits.softmax(dim=1)[:, 1].cpu().numpy()
            val_auc = roc_auc_score(data.y[val_mask].cpu().numpy(), proba[val_mask])
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = model.state_dict()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} – loss: {loss.item():.4f}, val AUC: {val_auc:.4f}")
        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs (no val improvement for {patience} steps).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        proba = logits.softmax(dim=1)[:, 1].cpu().numpy()
        test_auc = roc_auc_score(data.y[test_mask].cpu().numpy(), proba[test_mask])
    # Return additional information for further processing
    return test_auc, proba, test_mask.cpu().numpy(), data.y.cpu().numpy()

def main(argv: list[str] | None = None) -> None:
    """CLI entry point for GAT training.

    Parameters
    ----------
    argv : list[str], optional
        Command line arguments.  When ``None`` the arguments are
        obtained from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Train a GAT node classifier on UNSW‑NB15 and save results")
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
        default="gat",
        help="Section key in the model hyperparameter YAML to use (default: gat)",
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
        help="Optional path to node embeddings CSV (pca_x, pca_y)",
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
        help="Hidden dimension for each attention head (overrides config)",
    )
    parser.add_argument(
        "--heads",
        type=str,
        default=None,
        help="Comma‑separated number of heads for the first and second GAT layers (overrides config)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout probability applied inside the GAT layers (overrides config)",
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
    gat_cfg = model_cfg.get(args.model_key, {})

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
        gat_cfg.get("hidden_dim", get_nested(project_cfg, ("model", "hidden_dim"), 8))
    )
    dropout = args.dropout if args.dropout is not None else float(
        gat_cfg.get("dropout", get_nested(project_cfg, ("model", "dropout"), 0.6))
    )
    epochs = args.epochs if args.epochs is not None else int(
        gat_cfg.get("epochs", get_nested(project_cfg, ("training", "epochs"), 150))
    )
    learning_rate = args.learning_rate if args.learning_rate is not None else float(
        gat_cfg.get("lr", get_nested(project_cfg, ("training", "learning_rate"), 5e-3))
    )
    patience = args.patience if args.patience is not None else int(
        gat_cfg.get("patience", get_nested(project_cfg, ("training", "patience"), 40))
    )
    random_state = args.random_state if args.random_state is not None else int(
        get_nested(project_cfg, ("preprocessing", "random_state"), 42)
    )

    config_heads = gat_cfg.get("heads")
    if isinstance(config_heads, (list, tuple)):
        heads_source = config_heads
    elif config_heads is not None:
        heads_source = str(config_heads).split(',')
    else:
        heads_source = None

    if args.heads is not None:
        heads_values = [segment.strip() for segment in args.heads.split(',') if segment.strip()]
    elif heads_source is not None:
        heads_values = [str(item).strip() for item in heads_source]
    else:
        heads_values = []
    if heads_values:
        heads_vals = tuple(int(h) for h in heads_values)
        if len(heads_vals) == 1:
            heads_vals = (heads_vals[0], 1)
    else:
        heads_vals = (8, 1)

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

    # Feature selection: all numeric columns except 'ip' and 'attack_ratio'
    feature_cols = tuple(
        col for col in node_df.columns
        if col not in ('ip', 'attack_ratio') and pd.api.types.is_numeric_dtype(node_df[col])
    )
    if 'attack_ratio' in node_df.columns:
        label_counts = node_df['attack_ratio'].gt(0).value_counts().to_dict()
        print(f"Node class distribution (attack_ratio > 0): {label_counts}")
    # Build data
    data = build_pyg_data(
        node_df,
        edge_df,
        feature_cols,
        label_col='attack_ratio',
        scale_features=not args.no_scale,
    )

    # Train GAT and obtain predictions and masks
    test_auc, proba, test_mask, true_labels = train_gat_model(
        data,
        hidden_dim=hidden_dim,
        heads=heads_vals,
        epochs=epochs,
        lr=learning_rate,
        dropout=dropout,
        patience=patience,
        random_state=random_state,
    )
    print(f"Test ROC‑AUC: {test_auc:.3f}")

    # Save metrics
    import json
    from sklearn.metrics import roc_curve, f1_score
    metrics = {
        'gat_auc': float(test_auc),
        'num_nodes': int(len(true_labels)),
    }
    # Compute F1 score on test nodes using threshold 0.5
    f1 = f1_score(true_labels[test_mask], (proba[test_mask] >= 0.5).astype(int))
    metrics['gat_f1'] = float(f1)
    metrics_path = output_dir / 'metrics.json'
    if metrics_path.exists():
        # If metrics already exist, update existing JSON
        with metrics_path.open('r') as f:
            existing = json.load(f)
        existing.update(metrics)
        with metrics_path.open('w') as f:
            json.dump(existing, f, indent=2)
    else:
        with metrics_path.open('w') as f:
            json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(true_labels[test_mask], proba[test_mask])
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(fpr, tpr, label=f"GAT (AUC = {test_auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve – GAT')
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
