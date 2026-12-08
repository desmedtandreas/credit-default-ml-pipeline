"""Train, evaluate and save the stacked credit default model.

Usage:
    python -m credit_default.train                 # default hyperparameters
    python -m credit_default.train --tune          # tune the base models first (writes tuned_params.yaml)
    python -m credit_default.train --skip-cv       # faster: no cross-validation
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

from credit_default.config import DEFAULT_CONFIG, load_config
from credit_default.data import load_dataset
from credit_default.evaluate import auc, base_model_aucs, cross_validated_auc, plot_roc, save_json
from credit_default.models import build_stacking_pipeline
from credit_default.tuning import tune_base_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, help="training CSV (overrides the config)")
    parser.add_argument("--output-dir", type=Path, help="where to store the model and metrics (overrides the config)")
    parser.add_argument("--tune", action="store_true", help="tune the base models before training the stack")
    parser.add_argument("--skip-cv", action="store_true", help="skip cross-validation on the training set")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg, split_cfg = config["data"], config["split"]
    output_dir = args.output_dir or Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    X, y, _ = load_dataset(args.data or data_cfg["train_path"], data_cfg["target"], data_cfg["id_column"])
    if y is None:
        raise SystemExit(f"Target column '{data_cfg['target']}' not found in the training data")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_cfg["test_size"], stratify=y, random_state=split_cfg["random_state"]
    )
    print(f"Data: {len(X):,} rows, {X.shape[1]} columns, positive rate {y.mean():.2%}")
    print(f"Split: {len(X_train):,} train / {len(X_test):,} test (stratified)")

    params, tuning_scores = config["models"], {}
    if args.tune:
        print("Tuning base models ...")
        params, tuning_scores = tune_base_models(config, X_train, y_train)

    pipeline = build_stacking_pipeline(config, params)

    cv_scores = np.array([])
    if not args.skip_cv:
        folds = config["evaluation"]["cv_folds"]
        print(f"Cross-validating the full pipeline ({folds} folds) ...")
        cv_scores = cross_validated_auc(pipeline, X_train, y_train, folds, split_cfg["random_state"])

    print("Fitting on the training set ...")
    pipeline.fit(X_train, y_train)

    metrics = {
        "train_auc": auc(pipeline, X_train, y_train),
        "test_auc": auc(pipeline, X_test, y_test),
        "cv_auc_mean": float(cv_scores.mean()) if cv_scores.size else None,
        "cv_auc_std": float(cv_scores.std()) if cv_scores.size else None,
        "cv_auc_folds": cv_scores.tolist(),
        "base_model_test_auc": base_model_aucs(pipeline, X_test, y_test),
        "tuning_cv_auc": tuning_scores,
        "n_features_used": len(pipeline.named_steps["encode"].feature_names_in_),
        "dropped_columns": pipeline.named_steps["prune"].dropped_columns_,
        "model_params": {name: params[name] for name in config["stacking"]["base_models"]},
        "training_seconds": round(time.time() - started, 1),
    }

    joblib.dump(pipeline, output_dir / "model.joblib")
    if args.tune:
        with open(output_dir / "tuned_params.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({"models": metrics["model_params"]}, f, sort_keys=False)
    save_json(metrics, output_dir / "metrics.json")
    plot_roc(
        {
            "train": (y_train, pipeline.predict_proba(X_train)[:, 1]),
            "test": (y_test, pipeline.predict_proba(X_test)[:, 1]),
        },
        output_dir / "roc_curve.png",
    )

    print("\nResults")
    print(f"  train AUC        {metrics['train_auc']:.4f}")
    if cv_scores.size:
        print(f"  CV AUC           {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")
    print(f"  test AUC         {metrics['test_auc']:.4f}")
    for name, value in metrics["base_model_test_auc"].items():
        print(f"    {name:<14} {value:.4f}")
    print(f"\nSaved model and metrics to {output_dir}/ in {metrics['training_seconds']} s")


if __name__ == "__main__":
    main()
