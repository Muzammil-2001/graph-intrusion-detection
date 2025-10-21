# Graph-Based Intrusion Detection on UNSW-NB15

This project builds a reproducible pipeline for graph-driven anomaly detection on the UNSW-NB15 network intrusion dataset. Flows are preprocessed, aggregated into host-communication graphs, and analysed with both tabular baselines and graph neural networks (GNNs). The repository emphasises clear experimentation and comparability.

## Overview
- **Preprocessing**: `src/preprocess_data.py` ingests the official UNSW-NB15 splits, encodes categorical variables, and produces a robustly scaled feature table (`data/processed/unsw_nb15_scaled_features.parquet`).
- **Graph Construction**: `src/graph_construction.py` aggregates flows into an edge list with communication statistics and a node table with per-host activity summaries.
- **Embeddings**: `src/graph_embedding.py` performs PCA on node features to provide low-dimensional representations for graph visualisation.
- **Baselines**:
  - `src/baseline_training.py` trains logistic regression and random forest classifiers on the scaled tabular features.
  - `src/advanced_baseline_training.py` extends the comparison with XGBoost.
- **Graph Models**:
  - `src/train_gnn.py` fits a GraphSAGE node classifier using PyTorch Geometric.
  - `src/train_gat.py` trains a Graph Attention Network on the same graph data.
  - `src/train_gae.py` implements a graph autoencoder for unsupervised anomaly scoring.
- **Notebooks** (`notebooks/`): Document the exploratory analysis, feature engineering, graph construction, and comparative model evaluation in an interactive format.

## Quick Start

1. **Preprocess Data**:
   ```
   python -m src.preprocess_data
   ```
2. **Build Graph Features**:
   ```
   python -m src.graph_construction
   python -m src.graph_embedding
   ```
3. **Train Baselines and Graph Models**:
   ```
   python -m src.baseline_training
   python -m src.advanced_baseline_training
   python -m src.train_gnn
   python -m src.train_gat
   python -m src.train_gae
   ```
4. **Inspect Results**: Metrics and plots are saved under `results/`.

## Major Results
| Model                | ROC-AUC | F1 Score | Notes                                |
|----------------------|---------|----------|--------------------------------------|
| Logistic Regression  | 0.99+   | 0.94+    | Fast baseline on tabular features    |
| Random Forest        | ~1.00   | 0.97+    | Strong supervised benchmark          |
| XGBoost              | ~1.00   | 0.97+    | Matches RF       |
| GraphSAGE            | 1.00    | 1.00     | GNN with class-weighted loss         |
| GAT                  | 1.00    | 0.80     | Sensitive to threshold calibration   |
| Graph Autoencoder    | 0.62    | 0.33     | Unsupervised reconstruction baseline |

*(Values correspond to runs on the full UNSW-NB15 dataset after preprocessing. Exact numbers may vary with different seeds or splits.)*

## Repository Structure
```
├── configs/               # YAML configuration for paths and model hyperparameters
├── data/                  # Raw and processed datasets (raw files not tracked in VCS)
├── notebooks/             # Jupyter notebooks for exploration and reporting
├── results/               # Metrics JSON files, ROC curves, latent-space plots
└── src/                   # Modular Python code for preprocessing, modelling, utilities
```

## Next Steps
- **Temporal Graphs**: Incorporate time-aware edges or dynamic graph snapshots to capture evolving attack patterns.
- **Online Inference**: Wrap the trained GNN or XGBoost model in a real-time API for streaming detection scenarios.
- **Hyperparameter Search**: Systematically tune GNN architectures (depth, attention heads, sampling strategies) to close any residual gap with tabular baselines.
enchmark Expansion**: Evaluate on additional intrusion datasets (e.g., CICIDS2017) to demonstrate generalisation.

---
