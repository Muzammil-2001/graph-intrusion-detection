"""
Advanced baseline model training for UNSW‑NB15
=============================================

This module extends the basic baselines by training more expressive
models.  In addition to logistic regression and random forests, it
trains a gradient boosted tree ensemble (XGBoost) which often
produces state‑of‑the‑art results on tabular data.  The module can
serve both as a script for quick experimentation and as a library
routine for integration into a larger pipeline.

Usage from the command line::

    python -m src.advanced_baseline_training \
        --scaled-path data/processed/unsw_nb15_scaled_features.parquet

The output will report ROC‑AUC scores for all models on a held‑out
validation set.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from xgboost.core import XGBoostError


from .config import load_project_config, get_nested

def train_models(
    df: pd.DataFrame,
     random_state: int = 42,
    return_predictions: bool = False, xgb_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float] | Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Train several classifiers and return validation ROC‑AUC scores.

    Parameters
    ----------
    df : pd.DataFrame
        Scaled feature table.
    random_state : int, optional
        Seed for deterministic splitting and model reproducibility.
    return_predictions : bool, optional
        When ``True`` the function also returns the validation set
        predictions for each model as a dictionary mapping model
        names to arrays of probabilities.  These can be used for
        plotting ROC curves.  Default is ``False``.

    Returns
    -------
    Dict[str, float] or Tuple[Dict[str, float], Dict[str, np.ndarray]]
        Mapping of model names to their ROC‑AUC scores on the
        validation set.  If ``return_predictions`` is ``True`` a
        second dictionary containing probability predictions is
        returned.
    """

    X = df.drop(columns=['Label'])
    y = df['Label']
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=random_state
)

    # AUC scores and prediction dictionaries
    scores: Dict[str, float] = {}
    preds: Dict[str, np.ndarray] = {}

    # Logistic Regression
    log_reg = LogisticRegression(max_iter=5000, class_weight='balanced', n_jobs=None)
    log_reg.fit(X_train, y_train)
    log_pred = log_reg.predict_proba(X_val)[:, 1]
    scores['logistic_auc'] = roc_auc_score(y_val, log_pred)
    preds['logistic'] = log_pred

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        class_weight='balanced',
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict_proba(X_val)[:, 1]
    scores['random_forest_auc'] = roc_auc_score(y_val, rf_pred)
    preds['random_forest'] = rf_pred

    # XGBoost (attempt GPU acceleration when available)
    use_gpu = bool(torch and torch.cuda.is_available())
    xgb_params = {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "auc",
        "n_jobs": -1,
        "random_state": random_state,
    }
    if xgb_overrides:
        xgb_params.update(xgb_overrides)
    if use_gpu:
        xgb_params.update(tree_method='gpu_hist', predictor='gpu_predictor', device='cuda')
    else:
        xgb_params.setdefault('tree_method', 'hist')
    xgb = XGBClassifier(**xgb_params)
    try:
        xgb.fit(X_train, y_train)
    except XGBoostError as exc:
        if use_gpu:
            reason = str(exc).splitlines()[0]
            print(f"GPU-accelerated XGBoost unavailable, falling back to CPU: {reason}")
            xgb_params.pop('device', None)
            xgb_params.pop('predictor', None)
            xgb_params['tree_method'] = 'hist'
            xgb = XGBClassifier(**xgb_params)
            xgb.fit(X_train, y_train)
        else:
            raise
    xgb_pred = xgb.predict_proba(X_val)[:, 1]
    scores['xgboost_auc'] = roc_auc_score(y_val, xgb_pred)
    preds['xgboost'] = xgb_pred

    return (scores, preds) if return_predictions else scores

def main(argv: list[str] | None = None) -> None:
    """
    Parameters
    ----------
    argv : list[str], optional
        Command line arguments.  When ``None`` the arguments are taken
        from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Train advanced baseline models on UNSW‑NB15")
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
        "--scaled-path",
        type=Path,
        default=None,
        help="Path to the scaled flow features Parquet file (overrides config)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory in which to save metrics and plots (overrides config)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed for the stratified split (overrides config)",
    )
    parser.add_argument(
        "--save-roc",
        action='store_true',
        help="When set, save the ROC curve for the logistic regression model to the output directory",
    )
    args = parser.parse_args(argv)

    project_cfg, model_cfg = load_project_config(args.config, args.model_config)
    processed_dir = Path(get_nested(project_cfg, ("data", "processed_dir"), "data/processed"))
    scaled_filename = get_nested(project_cfg, ("files", "scaled_features"), "unsw_nb15_scaled_features.parquet")
    scaled_path = Path(args.scaled_path) if args.scaled_path else processed_dir / scaled_filename

    default_results = Path(get_nested(project_cfg, ("output", "results_dir"), "results")) / "advanced"
    output_dir = Path(args.output_dir) if args.output_dir else default_results
    output_dir.mkdir(parents=True, exist_ok=True)
    random_state = args.random_state if args.random_state is not None else int(get_nested(project_cfg, ("preprocessing", "random_state"), 42))

    print(f"Loading scaled features from {scaled_path} ...")
    df = pd.read_parquet(scaled_path)
    print(f"Loaded {len(df):,} samples with {len(df.columns)-1} features")

    # Train models and optionally obtain validation predictions
    xgb_overrides = model_cfg.get("xgboost", {})
    result = train_models(
        df,
        random_state=random_state,
        return_predictions=args.save_roc,
        xgb_overrides=xgb_overrides,
    )
    if args.save_roc:
        scores, preds = result
    else:
        scores = result
        preds = {}

    # Display the scores
    print("Validation ROC‑AUCs for advanced models:")
    for name, auc in scores.items():
        print(f"  {name}: {auc:.3f}")

    # Save metrics to a JSON file
    metrics_path = output_dir / 'metrics.json'
    import json
    with metrics_path.open('w') as f:
        json.dump(scores, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    if args.save_roc:
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        y = df['Label']
        # To compute ROC we need the true labels for the validation set; we have them inside preds mapping
        from sklearn.model_selection import train_test_split
        _, y_val = train_test_split(y, test_size=0.3, stratify=y, random_state=42)
        # Use logistic predictions
        if 'logistic' in preds:
            fpr, tpr, _ = roc_curve(y_val, preds['logistic'])
            plt.figure()
            plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {scores['logistic_auc']:.2f})")
            plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve – Logistic Regression')
            plt.legend()
            plt.tight_layout()
            roc_path = output_dir / 'roc_curve.png'
            plt.savefig(roc_path)
            plt.close()
            print(f"Saved ROC curve to {roc_path}")

if __name__ == '__main__':
    main()
