"""
Baseline model training for UNSW‑NB15
====================================

This module trains simple tabular classifiers on the scaled flow
features to establish a performance baseline.  Two models
are used: logistic regression and a random forest.  The metrics
reported include the ROC‑AUC on a held‑out validation set.  The
module can be used as a script or imported to expose the
``train_baselines`` function.

Usage from the command line::

    python -m src.baseline_training --scaled-path data/processed/unsw_nb15_scaled_features.parquet

"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from .config import load_project_config, get_nested

# helper functions
def plot_and_save_confusion_matrix(y_true, y_pred, model_name: str, results_dir: Path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    cm_path = results_dir / f"{model_name}_confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    return str(cm_path)

def plot_and_save_roc(y_true, y_proba, model_name: str, results_dir: Path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc_score(y_true, y_proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    roc_path = results_dir / f"{model_name}_roc_curve.png"
    plt.savefig(roc_path)
    plt.close()
    return str(roc_path)


def train_baselines(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
    results_dir: Path | None = None,
) -> Dict[str, float]:
    """Train baseline classifiers and return their validation ROC‑AUCs.

    Parameters
    ----------
    df : pd.DataFrame
        Scaled feature matrix 
    random_state : int, optional
        Seed used for stratified train/validation split, by default 42.

    Returns
    -------
    Dict[str, float]
        Dictionary containing ``logistic_auc`` and ``random_forest_auc``.
    """
    X = df.drop(columns=['Label'])
    y = df['Label']
    # Stratified split
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    results_path = Path(results_dir) if results_dir else Path("results")
    results_path.mkdir(parents=True, exist_ok=True)
    metrics = {}

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=10000, class_weight="balanced", n_jobs=None),

        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            n_jobs=-1, random_state=random_state)
    }

    for name, model in tqdm(models.items(), desc="Training models", ncols=80):
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_val)[:, 1]
        y_pred = model.predict(X_val)

        auc = roc_auc_score(y_val, y_proba)
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred)
        rec = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)

        roc_path = plot_and_save_roc(y_val, y_proba, name, results_path)
        cm_path = plot_and_save_confusion_matrix(y_val, y_pred, name, results_path)

        metrics[name] = {
            "roc_auc": auc,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_curve_path": roc_path,
            "confusion_matrix_path": cm_path,
        }

    # Save metrics as JSON
    metrics_path = results_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    return metrics

def main(argv: list[str] | None = None) -> None:
    """
    Parameters
    ----------
    argv : list[str], optional
        Command line arguments provided by the user.  When ``None``
        (the default) arguments are obtained from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Train baseline classifiers on scaled features")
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
        help="Path to the scaled feature Parquet file (overrides config)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory to write metrics and plots (overrides config)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed for the stratified split (overrides config)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="Validation split proportion (overrides config)",
    )
    args = parser.parse_args(argv)

    project_cfg, _ = load_project_config(args.config, None)
    processed_dir = Path(get_nested(project_cfg, ("data", "processed_dir"), "data/processed"))
    scaled_filename = get_nested(project_cfg, ("files", "scaled_features"), "unsw_nb15_scaled_features.parquet")
    scaled_path = Path(args.scaled_path) if args.scaled_path else processed_dir / scaled_filename
    results_dir = Path(args.results_dir) if args.results_dir else Path(get_nested(project_cfg, ("output", "results_dir"), "results"))
    random_state = args.random_state if args.random_state is not None else int(get_nested(project_cfg, ("preprocessing", "random_state"), 42))
    test_size = args.test_size if args.test_size is not None else float(get_nested(project_cfg, ("preprocessing", "test_size"), 0.3))

    print(f"Loading scaled features from {scaled_path} ...")
    df = pd.read_parquet(scaled_path)
    print(f"Loaded {len(df):,} rows and {len(df.columns)-1} feature columns")

    metrics = train_baselines(df, test_size=test_size, random_state=random_state, results_dir=results_dir)
    for name, vals in metrics.items():
        print(f"{name}:")
        print(f"  ROC-AUC: {vals['roc_auc']:.3f}")
        print(f"  Accuracy: {vals['accuracy']:.3f}")
        print(f"  Precision: {vals['precision']:.3f}")
        print(f"  Recall: {vals['recall']:.3f}")
        print(f"  F1: {vals['f1']:.3f}")
        print(f"  ROC Curve: {vals['roc_curve_path']}")
        print(f"  Confusion Matrix: {vals['confusion_matrix_path']}\n")


if __name__ == '__main__':
    main()
