"""Evaluation helpers: ROC AUC, cross-validation and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402


def auc(model, X: pd.DataFrame, y: pd.Series) -> float:
    return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))


def cross_validated_auc(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int = 5, random_state: int = 42
) -> np.ndarray:
    """ROC AUC per fold; the whole pipeline (preprocessing included) is refitted on every fold."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    return cross_val_score(clone(pipeline), X, y, cv=cv, scoring="roc_auc", n_jobs=1)


def base_model_aucs(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Test AUC of every base model inside a fitted stacking pipeline."""
    stacking = pipeline.named_steps["model"]
    if not hasattr(stacking, "named_estimators_"):
        return {}
    X_prepared = pipeline[:-1].transform(X)
    return {name: auc(model, X_prepared, y) for name, model in stacking.named_estimators_.items()}


def plot_roc(curves: dict[str, tuple[pd.Series, np.ndarray]], path: Path) -> None:
    """Plot ROC curves for ``{label: (y_true, y_score)}``."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, (y_true, y_score) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc_score(y_true, y_score):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(data: dict[str, Any], path: Path) -> None:
    def default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)

    path.write_text(json.dumps(data, indent=2, default=default), encoding="utf-8")
